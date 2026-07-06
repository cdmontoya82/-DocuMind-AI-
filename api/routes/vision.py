from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List
from core.vision_engine import VisionEngine
import tempfile, os

router = APIRouter()
vision_engine = VisionEngine()


class DetectedObject(BaseModel):
    label: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]


class VisionResponse(BaseModel):
    objects: List[DetectedObject]
    has_table: bool
    has_signature: bool
    has_stamp: bool
    has_barcode: bool
    document_type: str
    image_quality: str


@router.post("/detect", response_model=VisionResponse)
async def detect_objects(file: UploadFile = File(...)):
    """Detect objects, tables, signatures, stamps in document images."""
    allowed = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(400, f"Unsupported file type: {file.content_type}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = await vision_engine.detect(tmp_path)
        return result
    finally:
        os.unlink(tmp_path)


@router.post("/classify")
async def classify_document(file: UploadFile = File(...)):
    """Classify document type: invoice, contract, ID, form, etc."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = await vision_engine.classify(tmp_path)
        return result
    finally:
        os.unlink(tmp_path)
