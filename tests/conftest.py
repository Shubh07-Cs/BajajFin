"""Shared fixtures. All tests run offline: provider calls are replaced with fakes."""

import hashlib
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.services import llm_service, query_service


def _fake_vec(text: str, dim: int = 64) -> np.ndarray:
    """Bag-of-words hashing embedding: similar texts get similar vectors."""
    v = np.zeros(dim, dtype=np.float32)
    for word in text.lower().split():
        v[int(hashlib.md5(word.strip(".,?").encode()).hexdigest(), 16) % dim] += 1
    n = np.linalg.norm(v)
    return v / n if n else v


@pytest.fixture
def fake_providers(monkeypatch):
    calls = {"embed": 0, "llm": 0, "prompts": []}

    async def fake_embed_texts(texts, task_type="RETRIEVAL_DOCUMENT", provider=None):
        calls["embed"] += 1
        return np.stack([_fake_vec(t) for t in texts])

    async def fake_embed_queries(questions, provider=None):
        return np.stack([_fake_vec(q) for q in questions])

    async def fake_complete(prompt, provider=None):
        calls["llm"] += 1
        calls["prompts"].append(prompt)
        if "grace period" in prompt.rsplit("QUESTION:", 1)[-1].lower():
            return ('{"answer": "A grace period of thirty days is allowed.", "confidence": "high", '
                    '"rationale": "Stated in the premium clause.", "citations": [{"excerpt": 1, "reason": "Defines the grace period."}]}')
        return '{"answer": "%s", "confidence": "low", "rationale": "Not found.", "citations": []}' % llm_service.NOT_FOUND

    monkeypatch.setattr(query_service, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(query_service, "embed_queries", fake_embed_queries)
    monkeypatch.setattr(llm_service, "complete", fake_complete)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-key")
    return calls


POLICY_TEXT = (
    "Section 1. Premium payment. A grace period of thirty days is allowed for payment of the renewal premium. "
    "Coverage is not available during the grace period.\n\n"
    "Section 2. Pre-existing diseases are covered after thirty-six months of continuous coverage.\n\n"
    "Section 3. Maternity expenses are covered after the insured female has been covered for 24 months. "
    "The benefit is limited to two deliveries."
)


@pytest.fixture
def policy_pdf() -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for page, para in enumerate(POLICY_TEXT.split("\n\n")):
        y = 800
        words, line = para.split(), ""
        for w in words:
            if len(line) + len(w) > 90:
                c.drawString(40, y, line); y -= 16; line = ""
            line += w + " "
        c.drawString(40, y, line)
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def client(fake_providers):
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _reset_provider_state():
    """Providers disabled by one test (bad key, no credit) must not leak into the next."""
    from app.services import diagnostics, http_client

    http_client.reset_disabled()
    diagnostics._cache.update(at=0.0, result=None)
    yield
    http_client.reset_disabled()
