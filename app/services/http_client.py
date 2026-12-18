"""One shared HTTP client for the whole app, retries for provider APIs, plain-language
error messages, and a short "circuit breaker" so a provider with a bad key or no
credit isn't called again for every question."""

import asyncio
import json
import logging
import random
import time
from typing import Any, Dict, Optional, Tuple

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)

_client: Optional[httpx.AsyncClient] = None
_semaphore: Optional[asyncio.Semaphore] = None

RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
# Errors that won't fix themselves on a retry: bad key, no permission, no credit.
FATAL_STATUSES = {400, 401, 402, 403}
DISABLE_SECONDS = 300

# provider -> (reason, disabled_until)
_disabled: Dict[str, Tuple[str, float]] = {}

PROVIDER_NAMES = {"gemini": "Gemini", "openai": "OpenAI", "deepseek": "DeepSeek"}


class ProviderError(Exception):
    """An upstream LLM / embedding API failed. `reason` is written for humans."""

    def __init__(self, reason: str, provider: str = "", status: Optional[int] = None, fatal: bool = False):
        self.reason = reason
        self.provider = provider
        self.status = status
        self.fatal = fatal
        name = PROVIDER_NAMES.get(provider, provider)
        super().__init__(f"{name}: {reason}" if name else reason)


def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.REQUEST_TIMEOUT_SECONDS, connect=10),
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
            headers={"User-Agent": f"PolicyLens/{settings.VERSION}"},
        )
    return _client


def get_semaphore() -> asyncio.Semaphore:
    """Caps concurrent provider calls so we don't trip rate limits."""
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(settings.MAX_CONCURRENCY)
    return _semaphore


async def close_client() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


# --------------------------------------------------------------------------- errors

def explain(provider: str, status: int, body: str, model: str = "") -> str:
    """Turn a provider's raw error into one plain sentence saying what to do."""
    message, reason = "", ""
    try:
        err = json.loads(body).get("error", {})
        if isinstance(err, dict):
            message = str(err.get("message", ""))
            reason = str(err.get("status", "")) + " " + " ".join(
                str(d.get("reason", "")) for d in err.get("details", []) if isinstance(d, dict)
            )
            reason += " " + str(err.get("code", "")) + " " + str(err.get("type", ""))
        elif isinstance(err, str):
            message = err
    except (ValueError, AttributeError):
        message = body[:200]
    text = f"{message} {reason}".lower()

    if "request blocked" in text or "proxy" in text or "firewall" in text:
        return "a network firewall or proxy blocked the connection, so the key couldn't be checked. Try from a different network."
    if "leaked" in text:
        return "Google has blocked this API key because it was reported as leaked. Create a new key in Google AI Studio and put it in .env."
    if "api_key_invalid" in text or "api key not valid" in text or "invalid api key" in text or status == 401:
        return "the API key is not valid. It may have been deleted or mistyped. Create a new key and put it in .env."
    if "api key expired" in text or "expired" in text and "key" in text:
        return "the API key has expired. Create a new key and put it in .env."
    if status == 402 or "insufficient" in text or "balance" in text or "billing" in text:
        return "the account has no credit left. Add credit, or remove this key from .env so it isn't used."
    if status == 403:
        return ("the key isn't allowed to use this API. Check that the Generative Language API is enabled "
                "for the key's project and that the key has no restrictions blocking it.")
    if status == 404:
        return f"the model '{model}' isn't available to this key. Set a different model in .env." if model else \
            "the requested model or endpoint doesn't exist."
    if status == 429:
        return ("the rate limit or free-tier quota is used up. Wait a minute (or until tomorrow for daily limits), "
                "or check usage in Google AI Studio.")
    if status >= 500:
        return f"the service is having problems right now (HTTP {status}). Try again shortly."
    return f"HTTP {status}: {message or body[:200]}"


def check_available(provider: str) -> None:
    """Raise immediately if this provider recently failed with a key/credit error."""
    entry = _disabled.get(provider)
    if entry and entry[1] > time.time():
        raise ProviderError(entry[0] + " (skipped: failed recently)", provider, fatal=True)


def reset_disabled() -> None:
    _disabled.clear()


# --------------------------------------------------------------------------- requests

async def post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    provider: str = "",
    model: str = "",
    attempts: int = 3,
) -> Dict[str, Any]:
    """POST JSON with exponential backoff on rate limits / transient errors."""
    check_available(provider)
    last: Optional[ProviderError] = None
    for attempt in range(1, attempts + 1):
        try:
            async with get_semaphore():
                resp = await get_client().post(url, json=payload, headers=headers)
            if resp.status_code == 200:
                return resp.json()
            fatal = resp.status_code in FATAL_STATUSES and not (resp.status_code == 400 and "api key" not in resp.text.lower() and "api_key" not in resp.text.lower())
            last = ProviderError(explain(provider, resp.status_code, resp.text, model), provider, resp.status_code, fatal)
            logger.warning("%s HTTP %d: %s", provider, resp.status_code, resp.text[:300])
            if fatal:
                _disabled[provider] = (last.reason, time.time() + DISABLE_SECONDS)
                raise last
            if resp.status_code not in RETRY_STATUSES:
                raise last
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last = ProviderError(f"couldn't connect ({exc.__class__.__name__}). Check the internet connection.", provider)
        if attempt < attempts:
            delay = min(2 ** attempt, 20) * (0.5 + random.random())
            logger.warning("%s call failed (%s), retry %d in %.1fs", provider, last, attempt, delay)
            await asyncio.sleep(delay)
    raise last or ProviderError("unknown error", provider)


async def get_json(url: str, headers: Optional[Dict[str, str]] = None, provider: str = "", model: str = "") -> Dict[str, Any]:
    """Single GET used by the key checker (no retries)."""
    try:
        resp = await get_client().get(url, headers=headers, timeout=15)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise ProviderError(f"couldn't connect ({exc.__class__.__name__}). Check the internet connection.", provider)
    if resp.status_code != 200:
        raise ProviderError(explain(provider, resp.status_code, resp.text, model), provider, resp.status_code,
                            resp.status_code in FATAL_STATUSES)
    return resp.json()
