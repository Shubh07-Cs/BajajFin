"""Request / response models for the public API."""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.core.config import settings


class QueryRequest(BaseModel):
    """
    - documents: public URL of a PDF, DOCX, EML (email) or TXT file.
    - questions: natural-language questions about that document.
    - response_format: "detailed" (answer + clauses + rationale) or "simple"
      (a plain list of answer strings, the format most HackRx graders expect).
    """

    documents: str = Field(..., description="URL to the document (PDF / DOCX / EML / TXT)")
    questions: List[str] = Field(..., min_length=1, description="Natural-language questions")
    response_format: Literal["detailed", "simple"] = Field(
        "detailed", description="'detailed' or 'simple' (list of answer strings)"
    )

    @field_validator("documents")
    @classmethod
    def _check_url(cls, value: str) -> str:
        value = value.strip()
        if not value.lower().startswith(("http://", "https://")):
            raise ValueError("documents must be an http(s) URL")
        return value

    @field_validator("questions")
    @classmethod
    def _check_questions(cls, value: List[str]) -> List[str]:
        cleaned = [q.strip() for q in value if q and q.strip()]
        if not cleaned:
            raise ValueError("questions must contain at least one non-empty question")
        if len(cleaned) > settings.MAX_QUESTIONS:
            raise ValueError(f"at most {settings.MAX_QUESTIONS} questions per request")
        return cleaned


def _clean_questions(value: List[str]) -> List[str]:
    cleaned = [q.strip() for q in value if q and q.strip()]
    if not cleaned:
        raise ValueError("questions must contain at least one non-empty question")
    if len(cleaned) > settings.MAX_QUESTIONS:
        raise ValueError(f"at most {settings.MAX_QUESTIONS} questions per request")
    return cleaned


class AskRequest(BaseModel):
    """Questions about a document that was already added with POST /documents."""

    questions: List[str] = Field(..., min_length=1)
    response_format: Literal["detailed", "simple"] = "detailed"

    @field_validator("questions")
    @classmethod
    def _check_questions(cls, value: List[str]) -> List[str]:
        return _clean_questions(value)


class DocumentInfo(BaseModel):
    id: str = Field(..., description="Use this id with POST /documents/{id}/ask")
    name: str
    pages: int
    chunks: int
    cached: bool = Field(..., description="True if the document was already loaded")
    warning: Optional[str] = Field(None, description="Set when answers may be less accurate")


class Clause(BaseModel):
    """A passage of the document that supports an answer."""

    text: str = Field(..., description="Text of the matched passage")
    explanation: Optional[str] = Field(None, description="Why this passage is relevant")
    page: Optional[int] = Field(None, description="Page number (PDF) or section index, 1-based")
    score: Optional[float] = Field(None, description="Hybrid relevance score, 0..1")
    cited: Optional[bool] = Field(None, description="True if the answer relies on this passage")


class Answer(BaseModel):
    answer: str = Field(..., description="Direct answer to the question")
    clauses: List[Clause] = Field(default_factory=list, description="Supporting passages")
    decision_rationale: str = Field(..., description="How the answer was reached")
    confidence: Optional[Literal["high", "medium", "low"]] = Field(
        None, description="Model's confidence that the document answers the question"
    )


class QueryResponse(BaseModel):
    answers: List[Answer] = Field(..., description="One answer per question, in order")
    processing_time_ms: Optional[int] = None
    document_cached: Optional[bool] = Field(None, description="True if the document index was reused")
    warnings: List[str] = Field(default_factory=list, description="Problems that reduced answer quality")


class SimpleQueryResponse(BaseModel):
    answers: List[str]
