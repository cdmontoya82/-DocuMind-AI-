import asyncio
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class OCRResult:
    def __init__(self, text: str, confidence: float, engine_used: str):
        self.text = text
        self.confidence = confidence
        self.engine_used = engine_used
        self.word_count = len(text.split())


class OCREngine:
    """
    Dual-engine OCR: EasyOCR (primary) + Tesseract (fallback).
    For PDFs, uses pdfplumber for text layer, falls back to image OCR.
    """

    def __init__(self):
        self._easyocr_reader = None
        logger.info("OCREngine initialized (lazy loading)")

    def _get_easyocr(self):
        if self._easyocr_reader is None:
            import easyocr
            self._easyocr_reader = easyocr.Reader(["es", "en"], gpu=False)
            logger.info("EasyOCR loaded")
        return self._easyocr_reader

    async def extract(self, file_path: str, content_type: str) -> OCRResult:
        loop = asyncio.get_event_loop()
        if content_type == "application/pdf":
            return await loop.run_in_executor(None, self._extract_pdf, file_path)
        return await loop.run_in_executor(None, self._extract_image, file_path)

    def _extract_image(self, file_path: str) -> OCRResult:
        try:
            reader = self._get_easyocr()
            results = reader.readtext(file_path, detail=1)
            text = " ".join([r[1] for r in results])
            confidence = sum([r[2] for r in results]) / len(results) if results else 0.0
            return OCRResult(text=text, confidence=round(confidence, 3), engine_used="easyocr")
        except Exception as e:
            logger.warning(f"EasyOCR failed: {e}, falling back to Tesseract")
            return self._tesseract_fallback(file_path)

    def _tesseract_fallback(self, file_path: str) -> OCRResult:
        import pytesseract
        from PIL import Image
        img = Image.open(file_path)
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, lang="spa+eng")
        text = " ".join([w for w in data["text"] if w.strip()])
        confs = [c for c in data["conf"] if c != -1]
        confidence = sum(confs) / len(confs) / 100 if confs else 0.0
        return OCRResult(text=text, confidence=round(confidence, 3), engine_used="tesseract")

    def _extract_pdf(self, file_path: str) -> OCRResult:
        import pdfplumber
        full_text = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    full_text.append(text)

        if full_text:
            return OCRResult(
                text="\n".join(full_text),
                confidence=1.0,
                engine_used="pdfplumber",
            )

        # Scanned PDF — rasterize and OCR
        logger.info("No text layer in PDF, rasterizing...")
        from pdf2image import convert_from_path
        images = convert_from_path(file_path)
        all_text, all_conf = [], []
        reader = self._get_easyocr()
        for img in images:
            import numpy as np
            results = reader.readtext(np.array(img), detail=1)
            all_text.extend([r[1] for r in results])
            all_conf.extend([r[2] for r in results])
        text = " ".join(all_text)
        confidence = sum(all_conf) / len(all_conf) if all_conf else 0.0
        return OCRResult(text=text, confidence=round(confidence, 3), engine_used="easyocr+pdf2image")

    async def extract_from_url(self, url: str) -> OCRResult:
        import httpx
        import tempfile
        async with httpx.AsyncClient() as client:
            response = await client.get(url)
            response.raise_for_status()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(response.content)
            tmp_path = tmp.name
        return await self.extract(tmp_path, "image/jpeg")
