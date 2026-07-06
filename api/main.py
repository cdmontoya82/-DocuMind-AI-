from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from api.routes import ocr, vision, analyze, chat
from core.llm_engine import LLMEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Starting DocuMind AI...")
    yield
    logger.info("🛑 Shutting down DocuMind AI...")


app = FastAPI(
    title="DocuMind AI",
    description="OCR + Vision + LLM document intelligence powered by Ollama",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ocr.router, prefix="/ocr", tags=["OCR"])
app.include_router(vision.router, prefix="/vision", tags=["Vision"])
app.include_router(analyze.router, prefix="/analyze", tags=["Analyze"])
app.include_router(chat.router, prefix="/chat", tags=["Chat"])


@app.get("/")
async def root():
    return {
        "name": "DocuMind AI",
        "status": "running",
        "docs": "/docs",
        "endpoints": ["/ocr", "/vision", "/analyze", "/chat"],
    }


@app.get("/health")
async def health():
    return {"status": "ok"}
