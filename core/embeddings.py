import httpx
import numpy as np
import logging
import os
from typing import List

logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))


class EmbeddingEngine:
    """
    Semantic search using Ollama embeddings (nomic-embed-text).
    Chunks text, embeds with Ollama, searches via cosine similarity.
    """

    def chunk_text(self, text: str) -> List[str]:
        words = text.split()
        chunks = []
        for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
            chunk = " ".join(words[i: i + CHUNK_SIZE])
            if chunk.strip():
                chunks.append(chunk)
        logger.info(f"Split into {len(chunks)} chunks")
        return chunks

    async def embed(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        async with httpx.AsyncClient(timeout=30) as client:
            for text in texts:
                try:
                    response = await client.post(
                        f"{OLLAMA_URL}/api/embeddings",
                        json={"model": EMBED_MODEL, "prompt": text},
                    )
                    response.raise_for_status()
                    embeddings.append(response.json()["embedding"])
                except Exception as e:
                    logger.warning(f"Embedding failed for chunk, using zeros: {e}")
                    embeddings.append([0.0] * 768)
        return embeddings

    async def search(
        self,
        query: str,
        chunks: List[str],
        embeddings: List[List[float]],
        top_k: int = 3,
    ) -> List[str]:
        if not chunks:
            return []

        query_embedding = (await self.embed([query]))[0]
        scores = []
        for emb in embeddings:
            score = self._cosine_similarity(query_embedding, emb)
            scores.append(score)

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [chunks[i] for i in top_indices]

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        a, b = np.array(a), np.array(b)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)
