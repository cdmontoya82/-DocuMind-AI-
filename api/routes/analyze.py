from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from core.ocr_engine import OCREngine
from core.vision_engine import VisionEngine
from core.llm_engine import LLMEngine
import tempfile, os

router = APIRouter()
ocr_engine = OCREngine()
vision_engine = VisionEngine()
llm_engine = LLMEngine()


class AnalysisResponse(BaseModel):
    summary: str
    key_data: dict
    document_type: str
    entities: List[str]
    action_items: List[str]
    language: str
    confidence: float


@router.post("/full", response_model=AnalysisResponse)
async def full_analysis(
    file: UploadFile = File(...),
    language: Optional[str] = Form("auto"),
):
    """Full pipeline: OCR + Vision + LLM analysis in one shot."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        ocr_result = await ocr_engine.extract(tmp_path, file.content_type)
        vision_result = await vision_engine.detect(tmp_path) if "image" in file.content_type else None
        analysis = await llm_engine.analyze_document(
            text=ocr_result.text,
            vision_data=vision_result,
            language=language,
        )
        return analysis
    finally:
        os.unlink(tmp_path)


@router.post("/summarize")
async def summarize(text: str = Form(...), max_length: int = Form(200)):
    """Summarize plain text using Ollama LLM."""
    summary = await llm_engine.summarize(text, max_length)
    return {"summary": summary}


@router.post("/extract-fields")
async def extract_fields(
    file: UploadFile = File(...),
    fields: str = Form(...),  # comma-separated: "name,date,amount,invoice_number"
):
    """Extract specific fields from a document."""
    field_list = [f.strip() for f in fields.split(",")]

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        ocr_result = await ocr_engine.extract(tmp_path, file.content_type)
        extracted = await llm_engine.extract_fields(ocr_result.text, field_list)
        return {"fields": extracted}
    finally:
        os.unlink(tmp_path)
