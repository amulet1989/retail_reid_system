from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from sqlalchemy.orm import Session
from app.core.database import get_db, ProductModel, qdrant_client, redis_client
from app.schemas.product import ProductResponse, PredictionResult
from app.services.triton_client import TritonInferenceService
import uuid

router = APIRouter()
triton_service = TritonInferenceService()

COLLECTION_NAME = "products_reid"

@router.post("/ingest/", response_model=ProductResponse)
async def ingest_product(
    sku: str = Form(...),
    name: str = Form(...),
    category: str = Form(None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    # 1. Guardar en PostgreSQL
    db_product = ProductModel(sku=sku, name=name, category=category)
    db.add(db_product)
    db.commit()
    db.refresh(db_product)

    # 2. Extraer Embedding con Triton (DINOv2)
    image_bytes = await file.read()
    embedding = triton_service.get_global_embedding(image_bytes)

    # 3. Guardar en Qdrant (Vector DB)
    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            {
                "id": db_product.id,
                "vector": embedding.tolist(),
                "payload": {"sku": sku, "name": name}
            }
        ]
    )
    
    # TODO: Extraer y guardar descriptores de SuperPoint en Redis

    return db_product

@router.post("/predict/", response_model=PredictionResult)
async def predict_product(file: UploadFile = File(...)):
    image_bytes = await file.read()
    
    # 1. Extraer embedding del crop
    query_embedding = triton_service.get_global_embedding(image_bytes)

    # 2. Búsqueda ANN en Qdrant (Top 5)
    search_result = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_embedding.tolist(),
        limit=5
    )

    if not search_result:
        raise HTTPException(status_code=404, detail="No match found")

    # 3. TODO: Implementar Re-Ranking con LightGlue aquí usando el Top 5
    
    best_match = search_result[0]
    
    return PredictionResult(
        sku=best_match.payload["sku"],
        name=best_match.payload["name"],
        confidence_score=best_match.score,
        match_type="global_dino"
    )