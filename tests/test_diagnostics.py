"""Provider error messages, fallback reporting, the circuit breaker and the key checker."""

import asyncio
import json

import httpx
import pytest
import respx

from app.core.config import settings
from app.services import diagnostics, llm_service
from app.services.chunker import Chunk
from app.services.http_client import ProviderError, explain
from app.services.vector_search import Match

INVALID_KEY = json.dumps({"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                                    "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}})
LEAKED = json.dumps({"error": {"code": 403, "message": "Your API key was reported as leaked. Please use another API key.",
                               "status": "PERMISSION_DENIED"}})
DEEPSEEK_402 = json.dumps({"error": {"message": "Insufficient Balance", "type": "insufficient_balance_error"}})
MATCH = [Match(Chunk(0, "text", 1), 1.0)]


@pytest.mark.parametrize("status,body,expect", [
    (400, INVALID_KEY, "not valid"),
    (403, LEAKED, "leaked"),
    (402, DEEPSEEK_402, "no credit"),
    (429, "{}", "quota"),
    (404, "{}", "isn't available"),
    (503, "{}", "having problems"),
])
def test_explain_gives_plain_reasons(status, body, expect):
    assert expect in explain("gemini", status, body, "some-model")


def test_all_provider_errors_are_reported(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", "d")
    monkeypatch.setattr(settings, "OPENAI_API_KEY", None)
    monkeypatch.setattr(settings, "DEFAULT_LLM_PROVIDER", "gemini")
    with respx.mock:
        respx.post(url__regex=r".*:generateContent").mock(return_value=httpx.Response(400, text=INVALID_KEY))
        respx.post("https://api.deepseek.com/v1/chat/completions").mock(return_value=httpx.Response(402, text=DEEPSEEK_402))
        with pytest.raises(ProviderError) as err:
            asyncio.run(llm_service.answer_question("q", MATCH))
    msg = str(err.value)
    assert msg.index("Gemini: the API key is not valid") < msg.index("DeepSeek: the account has no credit")


def test_dead_provider_is_skipped_on_next_question(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(settings, "DEEPSEEK_API_KEY", None)
    monkeypatch.setattr(settings, "OPENAI_API_KEY", None)
    with respx.mock:
        route = respx.post(url__regex=r".*:generateContent").mock(return_value=httpx.Response(400, text=INVALID_KEY))
        for _ in range(3):
            with pytest.raises(ProviderError):
                asyncio.run(llm_service.answer_question("q", MATCH))
    assert route.call_count == 1


def _model(name):
    return httpx.Response(200, json={"name": f"models/{name}", "displayName": name})


def test_key_checker_success(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIza" + "x" * 35)
    with respx.mock:
        respx.get(url__regex=r".*/models/[^:]+$").mock(side_effect=lambda req: _model(req.url.path.split("/")[-1]))
        respx.post(url__regex=r".*:generateContent").mock(return_value=httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}))
        respx.post(url__regex=r".*:embedContent").mock(return_value=httpx.Response(200, json={"embedding": {"values": [0.1] * 768}}))
        steps = asyncio.run(diagnostics.check_gemini(full=True))
    assert all(s["ok"] for s in steps), steps
    assert len(steps) == 7  # key, 2 answer models, search model, 2 answers, embedding


def test_key_checker_stops_at_invalid_key(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIza" + "x" * 35)
    with respx.mock:
        route = respx.get(url__regex=r".*/models/.*").mock(return_value=httpx.Response(400, text=INVALID_KEY))
        steps = asyncio.run(diagnostics.check_gemini(full=True))
    assert not steps[-1]["ok"] and "not valid" in steps[-1]["detail"]
    assert route.call_count == 1


def test_key_checker_flags_missing_model(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIza" + "x" * 35)
    monkeypatch.setattr(settings, "GEMINI_CHAT_MODEL", "gemini-old")
    with respx.mock:
        respx.get(url__regex=r".*/models/gemini-old$").mock(return_value=httpx.Response(404, text="{}"))
        respx.get(url__regex=r".*/models/(gemini-embedding-001|gemini-flash-latest)$").mock(
            side_effect=lambda req: _model(req.url.path.split("/")[-1]))
        steps = asyncio.run(diagnostics.check_gemini())
    assert [s["ok"] for s in steps] == [True, False, True, True]
    assert "gemini-old" in steps[1]["detail"]


def test_key_checker_missing_key(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    steps = asyncio.run(diagnostics.check_gemini())
    assert steps[0]["ok"] is False


def test_health_reports_gemini_problem(client, monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AIza" + "x" * 35)
    with respx.mock:
        respx.get(url__regex=r".*generativelanguage.*").mock(return_value=httpx.Response(400, text=INVALID_KEY))
        body = client.get("/health?check=providers").json()
    assert body["status"] == "degraded"
    assert body["providers"]["gemini"]["ok"] is False
    assert any("not valid" in p for p in body["problems"])


def test_new_key_format_is_accepted(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "AQ.A" + "y" * 49)
    with respx.mock:
        respx.get(url__regex=r".*/models/.*").mock(side_effect=lambda req: _model(req.url.path.split("/")[-1]))
        steps = asyncio.run(diagnostics.check_gemini())
    assert diagnostics.overall_ok(steps)


def test_overloaded_model_falls_back_to_backup(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(settings, "GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "GEMINI_FALLBACK_MODELS", ["gemini-flash-latest"])

    async def no_sleep(_):
        return None

    monkeypatch.setattr("app.services.http_client.asyncio.sleep", no_sleep)
    busy = json.dumps({"error": {"code": 503, "message": "This model is currently experiencing high demand.", "status": "UNAVAILABLE"}})
    ok = {"candidates": [{"content": {"parts": [{"text": '{"answer": "from backup"}'}]}}]}
    with respx.mock:
        main = respx.post(url__regex=r".*/gemini-3.5-flash-lite:generateContent").mock(return_value=httpx.Response(503, text=busy))
        backup = respx.post(url__regex=r".*/gemini-flash-latest:generateContent").mock(return_value=httpx.Response(200, json=ok))
        text = asyncio.run(llm_service.complete("hi", "gemini"))
    assert text == '{"answer": "from backup"}'
    assert main.call_count == 2 and backup.call_count == 1


def test_wrong_model_name_does_not_disable_gemini(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(settings, "GEMINI_CHAT_MODEL", "no-such-model")
    monkeypatch.setattr(settings, "GEMINI_FALLBACK_MODELS", ["gemini-flash-latest"])
    ok = {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}
    with respx.mock:
        respx.post(url__regex=r".*/no-such-model:generateContent").mock(return_value=httpx.Response(404, text="{}"))
        respx.post(url__regex=r".*/gemini-flash-latest:generateContent").mock(return_value=httpx.Response(200, json=ok))
        assert asyncio.run(llm_service.complete("hi", "gemini")) == "{}"
