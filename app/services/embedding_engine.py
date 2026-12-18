"""Text embeddings via Gemini or OpenAI, batched, normalised and cached per text."""

import asyncio
import hashlib
import logging
from collections import OrderedDict
from typing import List, Optional

import numpy as np

from app.core.config import settings
from app.services.http_client import ProviderError, post_json

logger = logging.getLogger(__name__)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
OPENAI_BASE = "https://api.openai.com/v1"

GEMINI_BATCH = 100   # API maximum per batchEmbedContents call
OPENAI_BATCH = 256

# Small LRU so the same question asked twice is only embedded once.
_query_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
_QUERY_CACHE_MAX = 2000


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


async def _gemini_batch(texts: List[str], task_type: str) -> List[List[float]]:
    if not settings.GEMINI_API_KEY:
        raise ProviderError("no API key set (add GEMINI_API_KEY to .env)", "gemini", fatal=True)
    model = settings.GEMINI_EMBED_MODEL
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": t[:8000]}]},
                "taskType": task_type,
                "outputDimensionality": settings.EMBEDDING_DIMENSION,
            }
            for t in texts
        ]
    }
    data = await post_json(
        f"{GEMINI_BASE}/models/{model}:batchEmbedContents",
        payload,
        headers={"x-goog-api-key": settings.GEMINI_API_KEY},
        provider="gemini",
        model=model,
    )
    return [item["values"] for item in data["embeddings"]]


async def _openai_batch(texts: List[str], task_type: str) -> List[List[float]]:
    if not settings.OPENAI_API_KEY:
        raise ProviderError("no API key set (add OPENAI_API_KEY to .env)", "openai", fatal=True)
    payload = {"model": settings.OPENAI_EMBED_MODEL, "input": [t[:8000] for t in texts]}
    if settings.OPENAI_EMBED_MODEL.startswith("text-embedding-3"):
        payload["dimensions"] = settings.EMBEDDING_DIMENSION
    data = await post_json(
        f"{OPENAI_BASE}/embeddings",
        payload,
        headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
        provider="openai",
        model=settings.OPENAI_EMBED_MODEL,
    )
    return [item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"])]


async def embed_texts(
    texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT", provider: Optional[str] = None
) -> np.ndarray:
    """Embed many texts concurrently in API-sized batches. Returns an (n, dim) unit-norm matrix."""
    if not texts:
        return np.zeros((0, settings.EMBEDDING_DIMENSION), dtype=np.float32)
    provider = (provider or settings.DEFAULT_EMBEDDING_PROVIDER).lower()
    if provider == "gemini":
        fn, batch = _gemini_batch, GEMINI_BATCH
    elif provider == "openai":
        fn, batch = _openai_batch, OPENAI_BATCH
    else:
        raise ProviderError(f"Embedding provider '{provider}' is not supported (use gemini or openai)")

    batches = [texts[i:i + batch] for i in range(0, len(texts), batch)]
    results = await asyncio.gather(*(fn(b, task_type) for b in batches))
    vectors = [v for part in results for v in part]
    return _normalise(np.asarray(vectors, dtype=np.float32))


async def embed_queries(questions: List[str], provider: Optional[str] = None) -> np.ndarray:
    """Embed questions with the query task type, reusing cached vectors where possible."""
    keys = [hashlib.sha1(f"{provider}|{q}".encode()).hexdigest() for q in questions]
    missing = [(i, q) for i, (k, q) in enumerate(zip(keys, questions)) if k not in _query_cache]
    if missing:
        fresh = await embed_texts([q for _, q in missing], "RETRIEVAL_QUERY", provider)
        for (i, _), vec in zip(missing, fresh):
            _query_cache[keys[i]] = vec
            if len(_query_cache) > _QUERY_CACHE_MAX:
                _query_cache.popitem(last=False)
    return np.stack([_query_cache[k] for k in keys])
