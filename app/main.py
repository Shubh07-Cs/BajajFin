"""FastAPI application entry point."""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.endpoints import health_check, require_token, router as api_router, run_query
from app.core.config import settings
from app.services.http_client import close_client
from app.services.query_service import QueryService

logging.basicConfig(
    level=settings.LOG_LEVEL,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger("app")

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.query_service = QueryService()
    for problem in settings.validate():
        logger.warning("Config: %s", problem)
    logger.info(
        "%s v%s ready (LLM: %s / %s, embeddings: %s / %s, auth: %s)",
        settings.APP_NAME, settings.VERSION,
        settings.DEFAULT_LLM_PROVIDER, settings.GEMINI_CHAT_MODEL if settings.DEFAULT_LLM_PROVIDER == "gemini" else "",
        settings.DEFAULT_EMBEDDING_PROVIDER, settings.GEMINI_EMBED_MODEL if settings.DEFAULT_EMBEDDING_PROVIDER == "gemini" else "",
        "on" if settings.API_BEARER_TOKEN else "off",
    )
    yield
    await close_client()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description=(
        "Explainable, LLM-powered question answering over PDF, DOCX, email and text documents. "
        "Hybrid (semantic + keyword) retrieval, cited clauses with page numbers, per-document caching."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials="*" not in settings.CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Adds X-Request-ID and X-Process-Time-Ms headers and logs each API call."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    elapsed = int((time.perf_counter() - started) * 1000)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    if request.url.path not in ("/health", "/favicon.ico"):
        logger.info("%s %s -> %d in %d ms [%s]", request.method, request.url.path, response.status_code, elapsed, request_id)
    return response


app.include_router(api_router, prefix="/api/v1", tags=["queries"])

# Some graders call /hackrx/run without the /api/v1 prefix; serve both.
app.add_api_route("/hackrx/run", run_query, methods=["POST"], include_in_schema=False,
                  dependencies=[Depends(require_token)])
app.add_api_route("/health", health_check, methods=["GET"], include_in_schema=False)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/", include_in_schema=False)
async def root():
    """Home page: the question-answering tool itself."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/how-it-works", include_in_schema=False)
async def how_it_works():
    return FileResponse(STATIC_DIR / "how.html")


@app.get("/developers", include_in_schema=False)
async def developers():
    return FileResponse(STATIC_DIR / "developers.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
