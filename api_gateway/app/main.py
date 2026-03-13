from fastapi import FastAPI
from app.core.database import engine, Base, qdrant_client
from app.api.routes import router, COLLECTION_NAME
from qdrant_client.models import Distance, VectorParams

# Crear tablas en PostgreSQL
Base.metadata.create_all(bind=engine)

# Inicializar colección en Qdrant si no existe
try:
    qdrant_client.get_collection(COLLECTION_NAME)
except:
    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE), # Tamaño típico de DINOv2-base
    )

app = FastAPI(title="Retail ReID API Gateway")

app.include_router(router, prefix="/api/v1")

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "API Gateway is fully operational"}