import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router as tasks_router

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Verificación preventiva de configuración
    required_keys = ["PINECONE_API_KEY", "PINECONE_INDEX_NAME"]
    missing = [k for k in required_keys if not os.getenv(k)]
    if missing:
        print(f"ADVERTENCIA: Variables de entorno faltantes: {', '.join(missing)}")
    else:
        print("Configuración de entorno verificada correctamente.")

    print("Iniciando Rapanui Intelligence System...")
    yield
    print("Apagando API...")


app = FastAPI(
    title="Rapanui Intelligence Production API",
    description="Sistema Multi-Agente con RAG (Pinecone), HITL y Observabilidad LangSmith.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(tasks_router)


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "service": "rapanui-intelligence-api"}
