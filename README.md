```
retail_reid_system/
├── docker-compose.yml
├── .env
├── api_gateway/               # FastAPI Backend
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── core/              # Config, DB connections (Postgres, Qdrant, Redis)
│   │   ├── api/               # Endpoints (ingest, predict)
│   │   ├── services/          # Lógica de negocio y llamadas a Triton por gRPC
│   │   └── schemas/           # Pydantic models
├── web_ui/                    # Streamlit Frontend
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app.py
├── triton_model_repository/   # Modelos para Triton Server
│   ├── dinov2/
│   ├── sam2/
│   ├── superpoint/
│   └── lightglue/
└── db_data/                   # Volúmenes locales (ignorados en git)
    ├── postgres_data/
    ├── qdrant_data/
    └── redis_data/
    