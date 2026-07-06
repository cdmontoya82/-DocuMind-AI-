# 🧠 DocuMind AI

> OCR + Computer Vision + Local LLM (Ollama) document intelligence — fully private, no cloud required.

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)](https://fastapi.tiangolo.com)
[![Ollama](https://img.shields.io/badge/Ollama-local_LLM-orange)](https://ollama.ai)
[![Docker](https://img.shields.io/badge/Docker-Compose-blue)](https://docker.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## ✨ Features

| Feature | Technology |
|---|---|
| 📝 OCR (images + PDFs) | EasyOCR + Tesseract + pdfplumber |
| 👁️ Object / table / signature detection | YOLOv8 + OpenCV |
| 🧠 Document analysis & summarization | Ollama (Mistral / DeepSeek) |
| 💬 Chat with your documents | RAG + nomic-embed-text |
| 🔍 Semantic search | Ollama embeddings + cosine similarity |
| 🔒 100% local / private | No data leaves your machine |
| ☁️ Optional cloud fallback | Claude API (Anthropic) |
| 🐳 One-command deploy | Docker Compose |

---

## 🚀 Quick Start

### Prerequisites
- Docker + Docker Compose
- 8GB+ RAM (16GB recommended for vision models)
- (Optional) NVIDIA GPU for faster inference

### 1. Clone & run

```bash
git clone https://github.com/YOUR_USER/documind-ai.git
cd documind-ai
cp .env.example .env
docker compose -f docker/docker-compose.yml up
```

The first run will automatically pull:
- `mistral` — document analysis
- `nomic-embed-text` — semantic search
- `llama3.2-vision` — visual document classification

### 2. Open the API docs

```
http://localhost:8000/docs
```

---

## 📡 API Endpoints

### OCR
```http
POST /ocr/extract          # Upload image or PDF → get text
POST /ocr/extract-url      # URL → get text
```

### Vision
```http
POST /vision/detect        # Detect tables, signatures, stamps, barcodes
POST /vision/classify      # Classify document type via llama3.2-vision
```

### Analysis
```http
POST /analyze/full         # OCR + Vision + LLM in one shot
POST /analyze/summarize    # Summarize text
POST /analyze/extract-fields  # Extract specific fields (name, date, amount...)
```

### Chat (RAG)
```http
POST /chat/upload-document  # Upload doc, get session_id
POST /chat/message          # Ask questions about the document
DELETE /chat/session/{id}   # Clear session
```

---

## 💬 Example: Chat with a document

```bash
# 1. Upload
curl -X POST http://localhost:8000/chat/upload-document \
  -F "file=@invoice.pdf"
# → { "session_id": "abc-123", "chunks": 12 }

# 2. Chat
curl -X POST http://localhost:8000/chat/message \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc-123", "message": "What is the total amount?"}'
# → { "answer": "The total amount is $1,250.00 USD..." }
```

---

## ⚙️ Configuration

```env
# .env
OLLAMA_MODEL=mistral           # or deepseek-r1, llama3.1
EMBED_MODEL=nomic-embed-text
USE_CLAUDE_FALLBACK=true       # fallback to Claude API if Ollama fails
ANTHROPIC_API_KEY=sk-ant-...   # optional
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

### Switching models

```bash
# Pull a different model
docker exec -it documind-ollama ollama pull deepseek-r1

# Update .env
OLLAMA_MODEL=deepseek-r1

# Restart API
docker compose restart api
```

---

## 🏗️ Architecture

```
                    ┌─────────────────────────────────┐
                    │          FastAPI (port 8000)     │
                    │  /ocr  /vision  /analyze  /chat  │
                    └──────────┬──────────────────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
        ┌─────▼─────┐   ┌──────▼─────┐   ┌─────▼──────┐
        │ OCREngine │   │VisionEngine│   │ LLMEngine  │
        │EasyOCR    │   │YOLOv8      │   │            │
        │Tesseract  │   │OpenCV      │   │  Ollama ◄──┼── mistral
        │pdfplumber │   │pyzbar      │   │  (local)   │   deepseek-r1
        └───────────┘   └────────────┘   │            │   llama3.2-vision
                                         │  Claude API│
                                         │  (fallback)│
                                         └────────────┘
```

---

## 🤝 Contributing

PRs welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 📄 License

MIT — use it, fork it, sell it.
