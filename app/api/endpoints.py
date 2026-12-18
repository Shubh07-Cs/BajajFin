"""HTTP routes."""

import json
import logging
import secrets
import time
from typing import List, Optional, Union

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile, status

from app.core.config import settings
from app.models.schemas import AskRequest, DocumentInfo, QueryRequest, QueryResponse, SimpleQueryResponse
from app.services.diagnostics import provider_status
from app.services.document_parser import DocumentError
from app.services.http_client import ProviderError
from app.services.query_service import QueryService

router = APIRouter()
logger = logging.getLogger(__name__)


def get_service(request: Request) -> QueryService:
    return request.app.state.query_service


async def require_token(authorization: Optional[str] = Header(None)) -> None:
    """Enforced only when API_BEARER_TOKEN is configured."""
    expected = settings.API_BEARER_TOKEN
    if not expected:
        return
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, DocumentError):
        return HTTPException(status_code=exc.status_code, detail=str(exc))
    if isinstance(exc, ProviderError):
        return HTTPException(status_code=502, detail=str(exc))
    logger.exception("Unexpected error")
    return HTTPException(status_code=500, detail="Internal error while processing the request.")


def _respond(answers, response_format: str, started: float, cached: bool, warnings=None):
    if response_format == "simple":
        return SimpleQueryResponse(answers=[a.answer for a in answers])
    return QueryResponse(
        answers=answers,
        processing_time_ms=int((time.perf_counter() - started) * 1000),
        document_cached=cached,
        warnings=warnings or [],
    )


@router.post(
    "/hackrx/run",
    response_model=Union[QueryResponse, SimpleQueryResponse],
    dependencies=[Depends(require_token)],
    summary="Answer questions about a document at a URL",
)
async def run_query(payload: QueryRequest, service: QueryService = Depends(get_service)):
    started = time.perf_counter()
    try:
        doc, cached = await service.index_url(payload.documents)
        answers, warnings = await service.answer(doc, payload.questions)
    except Exception as exc:
        raise _error(exc)
    return _respond(answers, payload.response_format, started, cached, warnings)


@router.post(
    "/documents/upload",
    response_model=Union[QueryResponse, SimpleQueryResponse],
    dependencies=[Depends(require_token)],
    summary="Upload a file and ask questions about it",
)
async def upload_and_query(
    file: UploadFile = File(..., description="PDF, DOCX, EML or TXT file"),
    questions: List[str] = Form(..., description="Repeat the field, or send one JSON array string"),
    response_format: str = Form("detailed"),
    service: QueryService = Depends(get_service),
):
    started = time.perf_counter()
    # Accept either repeated form fields or a single JSON array.
    if len(questions) == 1 and questions[0].strip().startswith("["):
        try:
            questions = json.loads(questions[0])
        except json.JSONDecodeError:
            raise HTTPException(422, "questions is not valid JSON")
    questions = [q.strip() for q in questions if isinstance(q, str) and q.strip()]
    if not questions:
        raise HTTPException(422, "Provide at least one question.")
    if len(questions) > settings.MAX_QUESTIONS:
        raise HTTPException(422, f"At most {settings.MAX_QUESTIONS} questions per request.")

    content = await _read_upload(file)
    try:
        doc, cached = await service.index_bytes(content, file.filename or "upload", file.content_type)
        answers, warnings = await service.answer(doc, questions)
    except Exception as exc:
        raise _error(exc)
    return _respond(answers, "simple" if response_format == "simple" else "detailed", started, cached, warnings)


async def _read_upload(file: UploadFile) -> bytes:
    limit = settings.MAX_DOCUMENT_MB * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, f"File is larger than {settings.MAX_DOCUMENT_MB} MB.")
    if not content:
        raise HTTPException(422, "Uploaded file is empty.")
    return content


def _short_name(source: str) -> str:
    if source.startswith("http"):
        from urllib.parse import unquote, urlparse

        path = urlparse(source).path.rstrip("/")
        return unquote(path.split("/")[-1]) or urlparse(source).hostname or source
    return source


@router.post(
    "/documents",
    response_model=DocumentInfo,
    dependencies=[Depends(require_token)],
    summary="Add a document (file upload or link) so you can ask about it",
)
async def add_document(
    file: Optional[UploadFile] = File(None, description="PDF, DOCX, EML or TXT file"),
    url: Optional[str] = Form(None, description="Or a direct http(s) link to the file"),
    service: QueryService = Depends(get_service),
):
    try:
        if file is not None and file.filename:
            content = await _read_upload(file)
            doc, cached = await service.index_bytes(content, file.filename, file.content_type)
        elif url and url.strip():
            url = url.strip()
            if not url.lower().startswith(("http://", "https://")):
                raise HTTPException(422, "The link must start with http:// or https://")
            doc, cached = await service.index_url(url)
        else:
            raise HTTPException(422, "Send a file or a url.")
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc)
    warning = None
    if doc.keyword_only:
        warning = f"Meaning-based search is unavailable, so answers will use keyword search only. {doc.embed_error or ''}".strip()
    return DocumentInfo(id=doc.key, name=_short_name(doc.source), pages=doc.pages,
                        chunks=len(doc.index.chunks), cached=cached, warning=warning)


@router.post(
    "/documents/{doc_id}/ask",
    response_model=Union[QueryResponse, SimpleQueryResponse],
    dependencies=[Depends(require_token)],
    summary="Ask questions about a document added with POST /documents",
)
async def ask_document(doc_id: str, payload: AskRequest, service: QueryService = Depends(get_service)):
    started = time.perf_counter()
    doc = service.get(doc_id)
    if doc is None:
        raise HTTPException(404, "This document is no longer loaded on the server (it was restarted or the "
                                 "document expired). Add it again to keep asking.")
    try:
        answers, warnings = await service.answer(doc, payload.questions)
    except Exception as exc:
        raise _error(exc)
    return _respond(answers, payload.response_format, started, True, warnings)


@router.get("/documents", dependencies=[Depends(require_token)], summary="List cached document indexes")
async def list_documents(service: QueryService = Depends(get_service)):
    return {
        "cache_size": service.cache_size,
        "documents": [
            {
                "id": d.key,
                "source": d.source if not d.source.startswith("http") else d.source.split("?")[0],
                "pages": d.pages,
                "chunks": len(d.index.chunks),
                "index_build_ms": d.build_ms,
            }
            for d in service.cached()
        ],
    }


@router.delete("/documents/cache", dependencies=[Depends(require_token)], summary="Clear cached indexes")
async def clear_cache(service: QueryService = Depends(get_service)):
    return {"cleared": service.clear_cache()}


@router.get("/health", summary="Liveness and configuration check")
async def health_check(check: Optional[str] = None, service: QueryService = Depends(get_service)):
    """Add ?check=providers to also verify the Gemini key and models (free, cached for 5 minutes)."""
    problems = settings.validate()
    providers = None
    if check == "providers":
        providers = await provider_status()
        gemini = providers.get("gemini")
        if gemini and not gemini["ok"]:
            failed = next(c for c in gemini["checks"] if not c["ok"] and not c.get("optional"))
            problems.append(f"Gemini: {failed['detail']}")
    body = {
        "status": "ok" if not problems else "degraded",
        "version": settings.VERSION,
        "llm_provider": settings.DEFAULT_LLM_PROVIDER,
        "embedding_provider": settings.DEFAULT_EMBEDDING_PROVIDER,
        "configured_providers": settings.available_llm_providers(),
        "auth_required": bool(settings.API_BEARER_TOKEN),
        "cached_documents": len(service.cached()),
        "max_document_mb": settings.MAX_DOCUMENT_MB,
        "max_questions": settings.MAX_QUESTIONS,
        "problems": problems,
    }
    if providers is not None:
        body["providers"] = providers
    return body
