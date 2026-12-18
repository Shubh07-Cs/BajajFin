"""Checks that the configured AI keys and models actually work.

Light check (used by /health?check=providers): looks the models up. Free, uses no quota.
Full check (scripts/check_gemini.py): also makes one tiny answer with each answer model
and one tiny embedding, which catches overloaded models and used-up quotas too.
"""

import time
from typing import Callable, Dict, List, Optional

from app.core.config import settings
from app.services.http_client import ProviderError, get_json, post_json

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"

_cache: Dict[str, object] = {"at": 0.0, "result": None}
CACHE_SECONDS = 300


def _step(name: str, ok: bool, detail: str = "", optional: bool = False) -> Dict[str, object]:
    return {"check": name, "ok": ok, "detail": detail, "optional": optional}


def chat_models() -> List[str]:
    return [settings.GEMINI_CHAT_MODEL] + [m for m in settings.GEMINI_FALLBACK_MODELS if m != settings.GEMINI_CHAT_MODEL]


async def check_gemini(full: bool = False, progress: Optional[Callable[[str], None]] = None) -> List[Dict[str, object]]:
    say = progress or (lambda _msg: None)
    key = (settings.GEMINI_API_KEY or "").strip()
    steps: List[Dict[str, object]] = []
    if not key:
        return [_step("Gemini API key is set", False, "GEMINI_API_KEY is missing from .env.")]
    if key != settings.GEMINI_API_KEY or any(c in key for c in "\"' "):
        steps.append(_step("Gemini API key is set", False, "The key has quotes or spaces around it in .env. Remove them."))
        return steps
    # Google issues keys in more than one format (older 'AIza...' and newer 'AQ....'), so only the length is shown.
    steps.append(_step("Gemini API key is set", True, f"{len(key)} characters, starts with {key[:4]}"))

    headers = {"x-goog-api-key": key}
    models = chat_models()
    lookups = [("Answer model", m, i > 0) for i, m in enumerate(models)] + [("Search (embedding) model", settings.GEMINI_EMBED_MODEL, False)]
    for label, model, optional in lookups:
        label = f"{label} '{model}' exists" if not optional else f"Backup answer model '{model}' exists"
        say(f"Looking up {model}…")
        try:
            info = await get_json(f"{GEMINI_BASE}/models/{model}", headers, "gemini", model)
            steps.append(_step(label, True, info.get("displayName", ""), optional))
        except ProviderError as exc:
            steps.append(_step(label, False, exc.reason, optional))
            if exc.fatal:  # bad key: every other check would fail the same way
                return steps

    if full:
        answered = False
        for i, model in enumerate(models):
            say(f"Asking {model} for a one-word answer…")
            started = time.time()
            try:
                data = await post_json(
                    f"{GEMINI_BASE}/models/{model}:generateContent",
                    {"contents": [{"parts": [{"text": "Reply with the single word OK."}]}],
                     "generationConfig": {"maxOutputTokens": 512}},
                    headers, "gemini", model, attempts=1,
                )
                ok = bool(data.get("candidates"))
                steps.append(_step(f"'{model}' can answer", ok,
                                   f"replied in {time.time() - started:.1f} s" if ok else "The model returned no text.", i > 0))
                answered = answered or ok
            except ProviderError as exc:
                steps.append(_step(f"'{model}' can answer", False, exc.reason, i > 0))
        if not answered:
            steps.append(_step("At least one answer model works", False,
                               "No Gemini model answered. If they are 'busy', wait a few minutes and try again."))
        say(f"Creating a test embedding with {settings.GEMINI_EMBED_MODEL}…")
        try:
            data = await post_json(
                f"{GEMINI_BASE}/models/{settings.GEMINI_EMBED_MODEL}:embedContent",
                {"model": f"models/{settings.GEMINI_EMBED_MODEL}", "content": {"parts": [{"text": "test"}]},
                 "outputDimensionality": settings.EMBEDDING_DIMENSION},
                headers, "gemini", settings.GEMINI_EMBED_MODEL, attempts=1,
            )
            size = len(data.get("embedding", {}).get("values", []))
            steps.append(_step("Search embeddings work", size > 0, f"{size} dimensions"))
        except ProviderError as exc:
            steps.append(_step("Search embeddings work", False, exc.reason))
    return steps


def overall_ok(steps: List[Dict[str, object]]) -> bool:
    """Backup models may fail without making the whole setup fail."""
    return all(s["ok"] or s.get("optional") for s in steps)


async def provider_status(force: bool = False) -> Dict[str, object]:
    """Cached light check for the health endpoint and the website's status badge."""
    if not force and _cache["result"] is not None and time.time() - float(_cache["at"]) < CACHE_SECONDS:
        return _cache["result"]  # type: ignore[return-value]
    result: Dict[str, object] = {}
    if settings.GEMINI_API_KEY or "gemini" in (settings.DEFAULT_LLM_PROVIDER, settings.DEFAULT_EMBEDDING_PROVIDER):
        steps = await check_gemini(full=False)
        result["gemini"] = {"ok": overall_ok(steps), "checks": steps}
    _cache.update(at=time.time(), result=result)
    return result
