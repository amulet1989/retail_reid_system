import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Retail ReID API Gateway"
    
    # Relational DB
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "retail_admin")
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "secure_password_123")
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "retail_db")
    POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "postgres_db")
    POSTGRES_PORT: str = os.getenv("POSTGRES_PORT", "5432")
    
    # Vector DB
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "vector_db")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", 6333))
    
    # Cache
    REDIS_HOST: str = os.getenv("REDIS_HOST", "redis_cache")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", 6379))
    
    # Triton Server
    TRITON_GRPC_URL: str = os.getenv("TRITON_GRPC_URL", "triton_server:8001")

    @property
    def database_url(self) -> str:
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

settings = Settings()