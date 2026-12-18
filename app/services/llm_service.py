"""Answer generation. One LLM call per question returns the answer, a confidence,
a rationale and which retrieved passages support it (with a reason for each)."""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.core.config import settings
from app.services.http_client import ProviderError, post_json
from app.services.vector_search import Match

logger = logging.getLogger(__name__)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"

NOT_FOUND = "The document does not contain enough information to answer this question."

SYSTEM_PROMPT = """You answer questions about a single document (often an insurance policy, contract or HR/legal document) using ONLY the numbered excerpts provided.

Rules:
- Answer in 1-3 clear sentences. Lead with the direct answer (yes/no, the number, the period), then the key conditions or exceptions.
- Quote exact figures, durations, limits and defined terms as written in the excerpts (e.g. "thirty days", "24 months", "1% of Sum Insured").
- If the excerpts do not contain the answer, set answer to exactly: "{NOT_FOUND}" and confidence to "low". Never guess or use outside knowledge.
- "citations" lists the excerpt numbers that support the answer, each with a one-sentence reason.

Reply with JSON only, matching:
{"answer": string, "confidence": "high"|"medium"|"low", "rationale": string, "citations": [{"excerpt": int, "reason": string}]}""".replace("{NOT_FOUND}", NOT_FOUND)


class AllProvidersFailed(ProviderError):
    def __init__(self, errors: List[ProviderError]):
        self.errors = errors
        lines = [str(e) for e in errors] or ["no LLM provider is configured"]
        super().__init__("Every AI provider failed. " + " | ".join(lines), "", fatal=all(e.fatal for e in errors))


@dataclass
class GeneratedAnswer:
    answer: str
    rationale: str
    confidence: Optional[str] = None
    reasons: Dict[int, str] = field(default_factory=dict)  # excerpt number (1-based) -> reason


def build_context(matches: List[Match]) -> str:
    return "\n\n".join(
        f"[Excerpt {i}] (page {m.chunk.page})\n{m.chunk.text}" for i, m in enumerate(matches, start=1)
    )


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    # Model ignored JSON mode or was cut off: salvage the answer field, else use raw text.
    answer = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
    return {"answer": answer.group(1) if answer else raw, "confidence": None, "rationale": "", "citations": []}


async def _call_gemini(user_prompt: str) -> str:
    """Try the main Gemini model, then each fallback model if one is overloaded or slow."""
    if not settings.GEMINI_API_KEY:
        raise ProviderError("no API key set (add GEMINI_API_KEY to .env)", "gemini", fatal=True)
    models = [settings.GEMINI_CHAT_MODEL] + [m for m in settings.GEMINI_FALLBACK_MODELS if m != settings.GEMINI_CHAT_MODEL]
    reasons = []
    for model in models:
        try:
            return await _call_gemini_model(model, user_prompt)
        except ProviderError as exc:
            if exc.fatal:  # bad key / no permission: another model won't help
                raise
            reasons.append(f"{model}: {exc.reason}")
            logger.warning("Gemini model %s failed (%s); trying next model", model, exc.reason)
    raise ProviderError("all Gemini models failed. " + " / ".join(reasons), "gemini")


async def _call_gemini_model(model: str, user_prompt: str) -> str:
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": settings.TEMPERATURE,
            "maxOutputTokens": settings.MAX_TOKENS,
            "responseMimeType": "application/json",
        },
    }
    data = await post_json(
        f"{GEMINI_BASE}/models/{model}:generateContent",
        payload,
        headers={"x-goog-api-key": settings.GEMINI_API_KEY},
        provider="gemini",
        model=model,
        attempts=2,
    )
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
        raise ProviderError(f"returned no answer ({reason})", "gemini")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


async def _call_openai_compatible(url: str, key: Optional[str], model: str, user_prompt: str, name: str) -> str:
    if not key:
        raise ProviderError(f"no API key set (add {name.upper()}_API_KEY to .env)", name, fatal=True)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": settings.TEMPERATURE,
        "max_tokens": settings.MAX_TOKENS,
        "response_format": {"type": "json_object"},
    }
    data = await post_json(url, payload, headers={"Authorization": f"Bearer {key}"}, provider=name, model=model)
    return data["choices"][0]["message"]["content"] or ""


async def complete(user_prompt: str, provider: Optional[str] = None) -> str:
    provider = (provider or settings.DEFAULT_LLM_PROVIDER).lower()
    if provider == "gemini":
        return await _call_gemini(user_prompt)
    if provider == "openai":
        return await _call_openai_compatible(
            OPENAI_URL, settings.OPENAI_API_KEY, settings.OPENAI_CHAT_MODEL, user_prompt, "openai"
        )
    if provider == "deepseek":
        return await _call_openai_compatible(
            DEEPSEEK_URL, settings.DEEPSEEK_API_KEY, settings.DEEPSEEK_CHAT_MODEL, user_prompt, "deepseek"
        )
    raise ProviderError(f"unknown LLM provider '{provider}'", provider)


async def answer_question(question: str, matches: List[Match], provider: Optional[str] = None) -> GeneratedAnswer:
    if not matches:
        return GeneratedAnswer(NOT_FOUND, "No passages in the document matched the question.", "low")

    prompt = f"DOCUMENT EXCERPTS:\n{build_context(matches)}\n\nQUESTION: {question}"
    providers = [provider or settings.DEFAULT_LLM_PROVIDER]
    # Fall back to any other configured provider if the default one is down.
    providers += [p for p in settings.available_llm_providers() if p not in providers]

    errors: List[ProviderError] = []
    for name in providers:
        try:
            raw = await complete(prompt, name)
            break
        except ProviderError as exc:
            errors.append(exc)
            logger.warning("LLM provider %s failed: %s", name, exc)
    else:
        # Report every provider's reason, default provider first, so the real cause isn't hidden.
        raise AllProvidersFailed(errors)

    data = _parse_json(raw)
    reasons: Dict[int, str] = {}
    for cite in data.get("citations") or []:
        try:
            idx = int(cite.get("excerpt"))
        except (TypeError, ValueError, AttributeError):
            continue
        if 1 <= idx <= len(matches):
            reasons[idx] = str(cite.get("reason") or "").strip()

    confidence = data.get("confidence")
    if confidence not in {"high", "medium", "low"}:
        confidence = None
    rationale = str(data.get("rationale") or "").strip()
    if not rationale:
        rationale = f"Answered by {name} from the {len(matches)} most relevant passages (hybrid semantic + keyword search)."
    answer = str(data.get("answer") or "").strip() or NOT_FOUND
    return GeneratedAnswer(answer=answer, rationale=rationale, confidence=confidence, reasons=reasons)
