"""Per-document hybrid retrieval: dense vectors (cosine) + BM25 keywords.

Each document gets its own in-memory index, so answers can never pull text from a
different document (the old shared on-disk FAISS index did exactly that).
For policy documents a few hundred chunks is typical, so exact numpy search is
both faster and simpler than an ANN library.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from app.services.chunker import Chunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
_STOP = set(
    "a an and are as at be by can do does for from has have how i if in is it its of on or "
    "the this that to under what when where which who will with within any there their".split()
)


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=np.float32)
        self.avg = float(self.lens.mean()) if len(docs) else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs), dtype=np.float32)
        terms = set(tokenize(query))
        if not terms or not self.avg:
            return out
        for i, tf in enumerate(self.tfs):
            denom_base = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + denom_base)
            out[i] = s
        return out


@dataclass
class Match:
    chunk: Chunk
    score: float          # fused score, 0..1
    dense: float = 0.0    # cosine similarity
    keyword: float = 0.0  # normalised BM25


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-9 else (x - lo) / (hi - lo)


@dataclass
class DocumentIndex:
    chunks: List[Chunk]
    embeddings: Optional[np.ndarray]  # (n, dim) unit vectors, or None for keyword-only mode
    bm25: BM25 = field(init=False)

    def __post_init__(self):
        self.bm25 = BM25([c.text for c in self.chunks])

    @property
    def has_vectors(self) -> bool:
        return self.embeddings is not None and len(self.embeddings) == len(self.chunks)

    def search(self, question: str, query_vec: Optional[np.ndarray], top_k: int, alpha: float = 0.6) -> List[Match]:
        if not self.chunks:
            return []
        keyword = _minmax(self.bm25.scores(question))
        if self.has_vectors and query_vec is not None:
            dense = self.embeddings @ query_vec.astype(np.float32)
            fused = alpha * _minmax(dense) + (1 - alpha) * keyword
        else:
            dense = np.zeros(len(self.chunks), dtype=np.float32)
            fused = keyword
        order = np.argsort(-fused)[:top_k]
        return [
            Match(self.chunks[i], round(float(fused[i]), 4), round(float(dense[i]), 4), round(float(keyword[i]), 4))
            for i in order
        ]
