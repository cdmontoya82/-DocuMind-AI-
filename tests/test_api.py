import pytest
from fastapi.testclient import TestClient
from api.main import app
from unittest.mock import AsyncMock, patch

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "DocuMind AI"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@patch("core.ocr_engine.OCREngine.extract")
def test_ocr_extract(mock_extract):
    from core.ocr_engine import OCRResult
    mock_extract.return_value = OCRResult(
        text="Test document text",
        confidence=0.95,
        engine_used="easyocr",
    )
    with open("tests/fixtures/sample.jpg", "rb") as f:
        response = client.post(
            "/ocr/extract",
            files={"file": ("sample.jpg", f, "image/jpeg")},
        )
    assert response.status_code == 200
    data = response.json()
    assert "text" in data
    assert data["confidence"] == 0.95


@patch("core.llm_engine.LLMEngine.summarize")
def test_summarize(mock_summarize):
    mock_summarize.return_value = "This is a summary."
    response = client.post(
        "/analyze/summarize",
        data={"text": "A long document text here...", "max_length": 100},
    )
    assert response.status_code == 200
    assert "summary" in response.json()
