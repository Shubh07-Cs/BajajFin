"""Orchestrates the pipeline: document -> chunks -> index (cached) -> answers."""

import asyncio
import hashlib
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.core.config import settings
from app.models.schemas import Answer, Clause
from app.services.chunker import chunk_sections
from app.services.document_parser import DocumentError, Section, detect_type, extract_sections, parse_bytes
from app.services.embedding_engine import embed_queries, embed_texts
from app.services.http_client import ProviderError, get_client
from app.services.llm_service import answer_question
from app.services.vector_search import DocumentIndex

logger = logging.getLogger(__name__)


@dataclass
class IndexedDocument:
    key: str
    source: str
    index: DocumentIndex
    pages: int
    built_at: float
    build_ms: int
    keyword_only: bool
    embed_error: Optional[str] = None


class QueryService:
    """Holds an LRU cache of indexed documents and answers questions against them."""

    def __init__(self, cache_size: int = settings.DOCUMENT_CACHE_SIZE):
        self.cache_size = cache_size
        self._cache: "OrderedDict[str, IndexedDocument]" = OrderedDict()
        self._locks: Dict[str, asyncio.Lock] = {}

    # ------------------------------------------------------------------ cache

    @staticmethod
    def key_for(data: str | bytes) -> str:
        return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()[:32]

    def cached(self) -> List[IndexedDocument]:
        return list(self._cache.values())

    def clear_cache(self) -> int:
        n = len(self._cache)
        self._cache.clear()
        return n

    def _remember(self, doc: IndexedDocument) -> None:
        self._cache[doc.key] = doc
        self._cache.move_to_end(doc.key)
        while len(self._cache) > self.cache_size:
            evicted, _ = self._cache.popitem(last=False)
            self._locks.pop(evicted, None)

    # ------------------------------------------------------------------ indexing

    async def _build(self, key: str, source: str, sections: List[Section]) -> IndexedDocument:
        started = time.perf_counter()
        chunks = chunk_sections(sections, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
        if not chunks:
            raise DocumentError("The document contains no usable text.", 422)

        embeddings, keyword_only, embed_error = None, False, None
        try:
            embeddings = await embed_texts([c.text for c in chunks])
        except ProviderError as exc:
            # Keep working with keyword search rather than failing the whole request.
            logger.error("Embedding failed, falling back to keyword-only search: %s", exc)
            keyword_only, embed_error = True, str(exc)

        doc = IndexedDocument(
            key=key,
            source=source,
            index=DocumentIndex(chunks, embeddings),
            pages=max(s.page for s in sections),
            built_at=time.time(),
            build_ms=int((time.perf_counter() - started) * 1000),
            keyword_only=keyword_only,
            embed_error=embed_error,
        )
        logger.info("Indexed %s: %d chunks, %d pages in %d ms%s", source, len(chunks), doc.pages,
                    doc.build_ms, " (keyword-only)" if keyword_only else "")
        self._remember(doc)
        return doc

    def get(self, doc_id: str) -> Optional[IndexedDocument]:
        doc = self._cache.get(doc_id)
        if doc is not None:
            self._cache.move_to_end(doc_id)
        return doc

    def _usable(self, key: str) -> bool:
        """A cached index is reused, unless it was built without semantic search more than
        two minutes ago (the embedding service may be back by now)."""
        doc = self._cache.get(key)
        return doc is not None and not (doc.keyword_only and time.time() - doc.built_at > 120)

    async def _get_or_build(self, key: str, source: str, loader) -> Tuple[IndexedDocument, bool]:
        if self._usable(key):
            self._cache.move_to_end(key)
            return self._cache[key], True
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:  # two requests for the same new document only index it once
            if self._usable(key):
                return self._cache[key], True
            sections = await loader()
            return await self._build(key, source, sections), False

    async def index_url(self, url: str) -> Tuple[IndexedDocument, bool]:
        return await self._get_or_build(
            self.key_for(url), url, lambda: extract_sections(url, get_client())
        )

    async def index_bytes(self, content: bytes, filename: str, content_type: Optional[str] = None) -> Tuple[IndexedDocument, bool]:
        async def load():
            return await parse_bytes(content, detect_type(content, filename, content_type))
        return await self._get_or_build(self.key_for(content), filename, load)

    # ------------------------------------------------------------------ answering

    async def answer(self, doc: IndexedDocument, questions: List[str]) -> Tuple[List[Answer], List[str]]:
        """Returns (answers, warnings). Warnings explain any degraded behaviour to the user."""
        warnings: List[str] = []
        query_vecs = None
        if doc.index.has_vectors:
            try:
                query_vecs = await embed_queries(questions)
            except ProviderError as exc:
                logger.error("Query embedding failed, using keyword search only: %s", exc)
                warnings.append(f"Meaning-based search was unavailable, so keyword search was used. {exc}")
        elif doc.embed_error:
            warnings.append(f"Meaning-based search was unavailable, so keyword search was used. {doc.embed_error}")

        top_k = max(settings.TOP_K_RESULTS, settings.CONTEXT_CHUNKS)

        async def one(i: int, question: str) -> Answer:
            qvec = query_vecs[i] if query_vecs is not None else None
            matches = doc.index.search(question, qvec, top_k, settings.HYBRID_ALPHA)
            generated = await answer_question(question, matches[: settings.CONTEXT_CHUNKS])

            cited, uncited = [], []
            for n, m in enumerate(matches[: settings.TOP_K_RESULTS], start=1):
                reason = generated.reasons.get(n)
                clause = Clause(
                    text=m.chunk.text,
                    page=m.chunk.page,
                    score=m.score,
                    cited=bool(reason),
                    explanation=reason or f"Retrieved by hybrid search (semantic {m.dense:.2f}, keyword {m.keyword:.2f}).",
                )
                (cited if reason else uncited).append(clause)

            rationale = generated.rationale
            if query_vecs is None:
                rationale += " (Semantic search was unavailable; keyword search was used.)"
            return Answer(
                answer=generated.answer,
                clauses=cited + uncited,
                decision_rationale=rationale,
                confidence=generated.confidence,
            )

        answers = list(await asyncio.gather(*(one(i, q) for i, q in enumerate(questions))))
        return answers, warnings
