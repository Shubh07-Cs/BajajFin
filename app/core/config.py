"""Application configuration, read once from environment variables (and .env)."""

import logging
import os
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        logger.warning("Invalid integer for %s, using default %s", name, default)
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        logger.warning("Invalid float for %s, using default %s", name, default)
        return default


def _env_list(name: str, default: str) -> List[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


class Settings:
    """All tunables live here so nothing else reads os.environ directly."""

    # --- App ---------------------------------------------------------------
    APP_NAME: str = "Intelligent Query-Retrieval System"
    VERSION: str = "2.0.0"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "DEBUG" if _env_bool("DEBUG", False) else "INFO")
    CORS_ORIGINS: List[str] = _env_list("CORS_ORIGINS", "*")

    # Optional bearer token. When set, /hackrx/run and /documents/* require
    # "Authorization: Bearer <token>".
    API_BEARER_TOKEN: Optional[str] = os.getenv("API_BEARER_TOKEN") or None

    # --- Provider keys ------------------------------------------------------
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY") or None
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY") or None
    DEEPSEEK_API_KEY: Optional[str] = os.getenv("DEEPSEEK_API_KEY") or None

    # --- Models -------------------------------------------------------------
    # "gemini", "openai" or "deepseek" (DeepSeek has no embedding API, so it is LLM-only).
    DEFAULT_LLM_PROVIDER: str = os.getenv("DEFAULT_LLM_PROVIDER", "gemini").lower()
    DEFAULT_EMBEDDING_PROVIDER: str = os.getenv("DEFAULT_EMBEDDING_PROVIDER", "gemini").lower()

    # Flash-Lite is fast and rarely overloaded. If it is busy or times out, the models in
    # GEMINI_FALLBACK_MODELS are tried in order (gemini-flash-latest always points at
    # Google's current Flash model, so it never gets shut down under us).
    GEMINI_CHAT_MODEL: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    GEMINI_FALLBACK_MODELS: List[str] = _env_list("GEMINI_FALLBACK_MODELS", "gemini-flash-latest")
    GEMINI_EMBED_MODEL: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    OPENAI_CHAT_MODEL: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    OPENAI_EMBED_MODEL: str = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    DEEPSEEK_CHAT_MODEL: str = os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat")

    EMBEDDING_DIMENSION: int = _env_int("EMBEDDING_DIMENSION", 768)
    MAX_TOKENS: int = _env_int("MAX_TOKENS", 1024)
    TEMPERATURE: float = _env_float("TEMPERATURE", 0.1)
    REQUEST_TIMEOUT_SECONDS: float = _env_float("REQUEST_TIMEOUT_SECONDS", 30)

    # --- Retrieval ----------------------------------------------------------
    CHUNK_SIZE: int = _env_int("CHUNK_SIZE", 220)         # words per chunk
    CHUNK_OVERLAP: int = _env_int("CHUNK_OVERLAP", 40)    # words shared with the previous chunk
    TOP_K_RESULTS: int = _env_int("TOP_K_RESULTS", 6)     # chunks returned as clauses
    CONTEXT_CHUNKS: int = _env_int("CONTEXT_CHUNKS", 6)   # chunks sent to the LLM
    HYBRID_ALPHA: float = _env_float("HYBRID_ALPHA", 0.6) # weight of vectors vs keywords (0..1)

    # --- Limits & performance -----------------------------------------------
    MAX_DOCUMENT_MB: int = _env_int("MAX_DOCUMENT_MB", 25)
    MAX_QUESTIONS: int = _env_int("MAX_QUESTIONS", 50)
    MAX_CONCURRENCY: int = _env_int("MAX_CONCURRENCY", 8)   # parallel LLM/embedding calls
    DOCUMENT_CACHE_SIZE: int = _env_int("DOCUMENT_CACHE_SIZE", 20)
    ALLOW_PRIVATE_URLS: bool = _env_bool("ALLOW_PRIVATE_URLS", False)

    def available_llm_providers(self) -> List[str]:
        providers = []
        if self.GEMINI_API_KEY:
            providers.append("gemini")
        if self.OPENAI_API_KEY:
            providers.append("openai")
        if self.DEEPSEEK_API_KEY:
            providers.append("deepseek")
        return providers

    def validate(self) -> List[str]:
        """Return a list of configuration problems (logged at startup, never raised on import)."""
        problems = []
        if not self.available_llm_providers():
            problems.append("No LLM API key set (GEMINI_API_KEY, OPENAI_API_KEY or DEEPSEEK_API_KEY).")
        if self.DEFAULT_LLM_PROVIDER not in {"gemini", "openai", "deepseek"}:
            problems.append(f"Unknown DEFAULT_LLM_PROVIDER '{self.DEFAULT_LLM_PROVIDER}'.")
        if self.DEFAULT_EMBEDDING_PROVIDER not in {"gemini", "openai"}:
            problems.append(
                f"DEFAULT_EMBEDDING_PROVIDER must be 'gemini' or 'openai', got '{self.DEFAULT_EMBEDDING_PROVIDER}'."
            )
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            problems.append("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return problems


settings = Settings()
