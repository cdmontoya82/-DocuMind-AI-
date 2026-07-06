from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from core.ocr_engine import OCREngine
import tempfile, os

router = APIRouter()
ocr_engine = OCREngine()


class OCRResponse(BaseModel):
    text: str
    confidence: float
    engine_used: str
    word_count: int


@router.post("/extract", response_model=OCRResponse)
async def extract_text(file: UploadFile = File(...)):
    """Extract text from image or PDF using EasyOCR + Tesseract."""
    allowed = {"image/jpeg", "image/png", "image/webp", "application/pdf"}
    if file.content_type not in allowed:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = await ocr_engine.extract(tmp_path, file.content_type)
        return result
    finally:
        os.unlink(tmp_path)


@router.post("/extract-url")
async def extract_text_from_url(url: str):
    """Extract text from an image URL."""
    result = await ocr_engine.extract_from_url(url)
    return result
