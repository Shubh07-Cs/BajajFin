"""Exercise the real provider code against mocked HTTP responses."""

import asyncio
import json

import httpx
import numpy as np
import respx

from app.core.config import settings
from app.services import embedding_engine, llm_service


def test_gemini_batch_embedding_request_and_normalisation(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSION", 3)
    with respx.mock:
        route = respx.post(url__regex=r".*/models/gemini-embedding-001:batchEmbedContents").mock(
            return_value=httpx.Response(200, json={"embeddings": [{"values": [3, 4, 0]}, {"values": [0, 0, 2]}]})
        )
        out = asyncio.run(embedding_engine.embed_texts(["a", "b"], provider="gemini"))
    sent = json.loads(route.calls[0].request.content)
    assert route.calls[0].request.headers["x-goog-api-key"] == "k"
    assert sent["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert sent["requests"][0]["outputDimensionality"] == 3
    assert np.allclose(out[0], [0.6, 0.8, 0]) and np.allclose(out[1], [0, 0, 1])


def test_gemini_generate_skips_thought_parts(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    body = {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": '{"answer": "ok"}'}]}}]}
    with respx.mock:
        route = respx.post(url__regex=r".*:generateContent").mock(return_value=httpx.Response(200, json=body))
        text = asyncio.run(llm_service.complete("hi", "gemini"))
    assert text == '{"answer": "ok"}'
    sent = json.loads(route.calls[0].request.content)
    assert sent["generationConfig"]["responseMimeType"] == "application/json"
    assert settings.GEMINI_CHAT_MODEL in str(route.calls[0].request.url)


def test_retries_on_rate_limit(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")

    async def no_sleep(_):
        return None

    monkeypatch.setattr("app.services.http_client.asyncio.sleep", no_sleep)
    ok = {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}
    with respx.mock:
        route = respx.post(url__regex=r".*:generateContent").mock(
            side_effect=[httpx.Response(429, text="slow down"), httpx.Response(200, json=ok)]
        )
        assert asyncio.run(llm_service.complete("hi", "gemini")) == "{}"
    assert route.call_count == 2


def test_falls_back_to_second_provider(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "o")
    monkeypatch.setattr(settings, "DEFAULT_LLM_PROVIDER", "gemini")
    from app.services.chunker import Chunk
    from app.services.vector_search import Match

    with respx.mock:
        respx.post(url__regex=r".*:generateContent").mock(return_value=httpx.Response(400, text="bad key"))
        respx.post("https://api.openai.com/v1/chat/completions").mock(return_value=httpx.Response(200, json={
            "choices": [{"message": {"content": '{"answer": "from openai", "confidence": "medium", "citations": []}'}}]}))
        result = asyncio.run(llm_service.answer_question("q", [Match(Chunk(0, "text", 1), 1.0)]))
    assert result.answer == "from openai" and result.confidence == "medium"
