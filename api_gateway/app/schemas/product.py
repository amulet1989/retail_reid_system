from pydantic import BaseModel
from typing import Optional, Dict

class ProductCreate(BaseModel):
    sku: str
    name: str
    category: Optional[str] = None
    metadata_json: Optional[str] = None

class ProductResponse(ProductCreate):
    id: int

    class Config:
        from_attributes = True

class PredictionResult(BaseModel):
    sku: str
    name: str
    confidence_score: float
    match_type: str # "global_dino" o "local_lightglue"