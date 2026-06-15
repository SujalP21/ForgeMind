"""
Embedding utilities — generates vector embeddings for memory storage.
Uses text-embedding-3-small (1536 dimensions) via OpenAI-compatible API.
"""

from app.config import get_settings

settings = get_settings()

EMBEDDING_DIMENSION = 1536


async def embed_text(text: str) -> list[float]:
    """
    Generate a 1536-dimensional embedding for the given text.
    Used by MemoryService for pgvector storage and retrieval.
    """
    # TODO: Call OpenAICompatProvider.embed(text)
    # TODO: Return list[float] of length EMBEDDING_DIMENSION
    raise NotImplementedError


async def embed_batch(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a batch of texts."""
    # TODO: Batch embed for efficiency
    raise NotImplementedError
