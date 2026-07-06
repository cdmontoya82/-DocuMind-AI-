from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from core.llm_engine import LLMEngine
from core.ocr_engine import OCREngine
from core.embeddings import EmbeddingEngine
import tempfile, os

router = APIRouter()
llm_engine = LLMEngine()
ocr_engine = OCREngine()
embedding_engine = EmbeddingEngine()

# In-memory session store (use Redis in production)
sessions: dict = {}


class Message(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: List[str]
    history: List[Message]


@router.post("/upload-document")
async def upload_document(file: UploadFile = File(...), session_id: Optional[str] = None):
    """Upload a document to chat with. Returns a session_id."""
    import uuid
    sid = session_id or str(uuid.uuid4())

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        ocr_result = await ocr_engine.extract(tmp_path, file.content_type)
        chunks = embedding_engine.chunk_text(ocr_result.text)
        embeddings = await embedding_engine.embed(chunks)

        sessions[sid] = {
            "chunks": chunks,
            "embeddings": embeddings,
            "history": [],
            "filename": file.filename,
        }

        return {
            "session_id": sid,
            "filename": file.filename,
            "chunks": len(chunks),
            "message": "Document ready. Start chatting!",
        }
    finally:
        os.unlink(tmp_path)


@router.post("/message", response_model=ChatResponse)
async def chat_message(req: ChatRequest):
    """Send a message and get an answer grounded in the uploaded document."""
    if req.session_id not in sessions:
        raise HTTPException(404, "Session not found. Upload a document first.")

    session = sessions[req.session_id]
    relevant_chunks = await embedding_engine.search(
        query=req.message,
        chunks=session["chunks"],
        embeddings=session["embeddings"],
        top_k=3,
    )

    answer = await llm_engine.chat(
        question=req.message,
        context=relevant_chunks,
        history=session["history"],
    )

    session["history"].append(Message(role="user", content=req.message))
    session["history"].append(Message(role="assistant", content=answer))

    return ChatResponse(
        session_id=req.session_id,
        answer=answer,
        sources=relevant_chunks,
        history=session["history"],
    )


@router.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Clear a chat session."""
    sessions.pop(session_id, None)
    return {"deleted": session_id}
