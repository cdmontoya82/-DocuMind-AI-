import httpx
import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
CLAUDE_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
USE_CLAUDE_FALLBACK = os.getenv("USE_CLAUDE_FALLBACK", "true").lower() == "true"


class LLMEngine:
    """
    LLM orchestration:
    - Primary: Ollama (local, private, free)
    - Fallback: Claude API (Anthropic) if Ollama is unavailable
    """

    async def _ollama(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
            )
            response.raise_for_status()
            return response.json()["message"]["content"]

    async def _claude(self, prompt: str, system: str = "") -> str:
        if not CLAUDE_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY not set")
        headers = {
            "x-api-key": CLAUDE_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": "claude-sonnet-4-6",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system

        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=body,
            )
            response.raise_for_status()
            return response.json()["content"][0]["text"]

    async def generate(self, prompt: str, system: str = "") -> str:
        try:
            return await self._ollama(prompt, system)
        except Exception as e:
            logger.warning(f"Ollama failed: {e}")
            if USE_CLAUDE_FALLBACK:
                logger.info("Falling back to Claude API")
                return await self._claude(prompt, system)
            raise

    async def analyze_document(self, text: str, vision_data: Optional[dict], language: str) -> dict:
        system = (
            "You are a document intelligence expert. "
            "Analyze documents and return structured JSON only. No markdown, no explanation."
        )
        vision_context = ""
        if vision_data:
            vision_context = f"\nVisual analysis: {json.dumps(vision_data)}"

        prompt = f"""Analyze this document text and return a JSON with:
- summary (string, 2-3 sentences)
- key_data (dict with important fields like dates, amounts, names, IDs)
- document_type (string)
- entities (list of named entities)
- action_items (list of required actions if any)
- language (detected language code)
- confidence (0.0-1.0)

Document text:
{text[:4000]}
{vision_context}

Return only valid JSON."""

        raw = await self.generate(prompt, system)
        try:
            clean = raw.strip().lstrip("```json").rstrip("```").strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            return {
                "summary": raw[:300],
                "key_data": {},
                "document_type": "unknown",
                "entities": [],
                "action_items": [],
                "language": language,
                "confidence": 0.5,
            }

    async def summarize(self, text: str, max_length: int = 200) -> str:
        prompt = f"Summarize the following text in {max_length} words or less:\n\n{text[:4000]}"
        return await self.generate(prompt)

    async def extract_fields(self, text: str, fields: list) -> dict:
        fields_str = ", ".join(fields)
        prompt = f"""Extract the following fields from the document text: {fields_str}
Return a JSON object with these exact keys. Use null if a field is not found.

Document:
{text[:4000]}

Return only valid JSON."""
        raw = await self.generate(prompt)
        try:
            clean = raw.strip().lstrip("```json").rstrip("```").strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            return {f: None for f in fields}

    async def chat(self, question: str, context: list, history: list) -> str:
        context_str = "\n---\n".join(context)
        history_str = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history[-6:]])

        prompt = f"""You are a helpful assistant that answers questions about documents.
Use only the provided context to answer. If the answer is not in the context, say so.

DOCUMENT CONTEXT:
{context_str}

CONVERSATION HISTORY:
{history_str}

USER QUESTION: {question}

Answer:"""
        return await self.generate(prompt)
