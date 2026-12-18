from app.services.chunker import Chunk
from app.services.vector_search import BM25, DocumentIndex
from tests.conftest import _fake_vec
import numpy as np

CHUNKS = [
    Chunk(0, "A grace period of thirty days is allowed for premium payment.", 1),
    Chunk(1, "Cataract surgery has a waiting period of two years.", 2),
    Chunk(2, "Organ donor medical expenses are covered for harvesting the organ.", 3),
]


def test_bm25_ranks_keyword_match_first():
    scores = BM25([c.text for c in CHUNKS]).scores("waiting period for cataract")
    assert scores.argmax() == 1


def test_keyword_only_index_works_without_vectors():
    index = DocumentIndex(CHUNKS, None)
    assert not index.has_vectors
    assert index.search("organ donor", None, top_k=1)[0].chunk.id == 2


def test_hybrid_search_returns_scores_between_0_and_1():
    emb = np.stack([_fake_vec(c.text) for c in CHUNKS])
    index = DocumentIndex(CHUNKS, emb)
    matches = index.search("grace period premium", _fake_vec("grace period premium"), top_k=3)
    assert matches[0].chunk.id == 0
    assert all(0 <= m.score <= 1 for m in matches)
