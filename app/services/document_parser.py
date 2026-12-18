"""Download documents and turn them into page-tagged text sections.

Supported: PDF (incl. tables), DOCX (paragraphs + tables), EML emails, plain text / markdown.
"""

import asyncio
import email
import io
import ipaddress
import logging
import os
import re
import socket
from dataclasses import dataclass
from email import policy
from typing import List, Optional
from urllib.parse import urlparse

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


class DocumentError(Exception):
    """Raised for problems the caller caused (bad URL, unsupported file, empty document)."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class Section:
    page: int  # 1-based page (PDF) or section number (other formats)
    text: str


# --------------------------------------------------------------------------- download

def _assert_public_host(url: str) -> None:
    """Basic SSRF guard: refuse URLs that resolve to private / loopback addresses."""
    if settings.ALLOW_PRIVATE_URLS:
        return
    host = urlparse(url).hostname
    if not host:
        raise DocumentError("Document URL has no host.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise DocumentError(f"Could not resolve host '{host}'.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise DocumentError("Document URL points to a private network address.", 400)


def _download_message(status: int) -> str:
    tail = " Check that the link opens in your browser, or upload the file instead."
    if status == 404:
        return "The link returned 'not found' (HTTP 404). The file may have been moved or deleted." + tail
    if status in (401, 403):
        return f"The link refused access (HTTP {status}). It may have expired or need a sign-in." + tail
    if status == 429:
        return "The website is rate-limiting downloads (HTTP 429). Wait a moment and try again, or upload the file instead."
    if status >= 500:
        return f"The website hosting the file is having problems (HTTP {status}). Try again later, or upload the file instead."
    return f"The document couldn't be downloaded (HTTP {status})." + tail


async def download(url: str, client: httpx.AsyncClient) -> tuple[bytes, Optional[str]]:
    """Download with a hard size cap. Returns (content, content_type)."""
    await asyncio.to_thread(_assert_public_host, url)
    limit = settings.MAX_DOCUMENT_MB * 1024 * 1024
    try:
        async with client.stream("GET", url, follow_redirects=True) as resp:
            if resp.status_code >= 400:
                raise DocumentError(_download_message(resp.status_code), 400)
            declared = int(resp.headers.get("content-length") or 0)
            if declared > limit:
                raise DocumentError(f"Document is larger than {settings.MAX_DOCUMENT_MB} MB.", 413)
            buf = bytearray()
            async for chunk in resp.aiter_bytes():
                buf.extend(chunk)
                if len(buf) > limit:
                    raise DocumentError(f"Document is larger than {settings.MAX_DOCUMENT_MB} MB.", 413)
            return bytes(buf), resp.headers.get("content-type")
    except httpx.HTTPError as exc:
        raise DocumentError(f"Could not download document: {exc.__class__.__name__}", 400)


# --------------------------------------------------------------------------- type detection

def detect_type(content: bytes, filename_or_url: str = "", content_type: Optional[str] = None) -> str:
    """Work out the file type from magic bytes first, then extension, then Content-Type."""
    head = content[:8]
    if head.startswith(b"%PDF"):
        return "pdf"
    ext = os.path.splitext(urlparse(filename_or_url).path or filename_or_url)[1].lower()
    if head.startswith(b"PK") and (ext == ".docx" or not ext or "officedocument" in (content_type or "")):
        return "docx"
    if ext in (".eml", ".msg") or (content_type or "").startswith("message/rfc822"):
        return "eml"
    if ext in (".txt", ".md", ".text") or (content_type or "").startswith("text/plain"):
        return "txt"
    if ext == ".pdf" or "pdf" in (content_type or ""):
        return "pdf"  # extension says PDF but bytes don't; let the parser report the error
    if ext == ".docx":
        return "docx"
    if "html" in (content_type or "") or content[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")):
        raise DocumentError(
            "The link opened a web page, not a file. For Google Drive or OneDrive use a direct download link, "
            "or download the file and upload it instead.", 415
        )
    # Last resort: looks like an email?
    sample = content[:2000].decode("utf-8", errors="ignore")
    if re.search(r"^(From|Subject|To):", sample, re.MULTILINE) and "\n\n" in sample:
        return "eml"
    raise DocumentError(
        "Unsupported document type. Supported: PDF, DOCX, EML (email) and TXT.", 415
    )


# --------------------------------------------------------------------------- parsers

def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(content: bytes) -> List[Section]:
    import pdfplumber

    sections: List[Section] = []
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                parts = [page.extract_text() or ""]
                # Tables often hold the key numbers in policy docs (limits, waiting periods).
                try:
                    for table in page.extract_tables() or []:
                        rows = [" | ".join((cell or "").strip() for cell in row) for row in table if row]
                        if rows:
                            parts.append("\n".join(rows))
                except Exception:  # table extraction is best-effort
                    pass
                text = _clean("\n".join(parts))
                if text:
                    sections.append(Section(page=number, text=text))
    except Exception as exc:
        raise DocumentError(f"Could not read PDF: {exc}", 422)
    return sections


def _parse_docx(content: bytes) -> List[Section]:
    from docx import Document

    try:
        doc = Document(io.BytesIO(content))
    except Exception as exc:
        raise DocumentError(f"Could not read DOCX: {exc}", 422)

    sections: List[Section] = []
    current: List[str] = []

    def flush():
        text = _clean("\n".join(current))
        if text:
            sections.append(Section(page=len(sections) + 1, text=text))
        current.clear()

    for para in doc.paragraphs:
        # Start a new section at each heading so citations point somewhere useful.
        if para.style is not None and para.style.name.lower().startswith("heading") and current:
            flush()
        if para.text.strip():
            current.append(para.text)
    flush()
    for table in doc.tables:
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        text = _clean("\n".join(rows))
        if text:
            sections.append(Section(page=len(sections) + 1, text=text))
    return sections


def _parse_eml(content: bytes) -> List[Section]:
    msg = email.message_from_bytes(content, policy=policy.default)
    header = "\n".join(
        f"{name}: {msg[name]}" for name in ("From", "To", "Cc", "Date", "Subject") if msg[name]
    )
    body_part = msg.get_body(preferencelist=("plain", "html"))
    body = body_part.get_content() if body_part is not None else ""
    if body_part is not None and body_part.get_content_type() == "text/html":
        body = re.sub(r"<[^>]+>", " ", body)
    text = _clean(f"{header}\n\n{body}")
    return [Section(page=1, text=text)] if text else []


def _parse_txt(content: bytes) -> List[Section]:
    text = content.decode("utf-8", errors="replace")
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    # Group paragraphs into ~1500-word sections so "page" stays meaningful.
    sections, buf, words = [], [], 0
    for block in blocks:
        buf.append(block)
        words += len(block.split())
        if words >= 1500:
            sections.append(Section(page=len(sections) + 1, text=_clean("\n\n".join(buf))))
            buf, words = [], 0
    if buf:
        sections.append(Section(page=len(sections) + 1, text=_clean("\n\n".join(buf))))
    return sections


_PARSERS = {"pdf": _parse_pdf, "docx": _parse_docx, "eml": _parse_eml, "txt": _parse_txt}


async def parse_bytes(content: bytes, doc_type: str) -> List[Section]:
    """Parse in a worker thread so big PDFs don't block the event loop."""
    if doc_type not in _PARSERS:
        raise DocumentError(f"Unsupported document type '{doc_type}'.", 415)
    sections = await asyncio.to_thread(_PARSERS[doc_type], content)
    if not sections:
        raise DocumentError(
            "No text could be extracted. If this is a scanned PDF it needs OCR first.", 422
        )
    return sections


async def extract_sections(url: str, client: httpx.AsyncClient) -> List[Section]:
    content, content_type = await download(url, client)
    doc_type = detect_type(content, url, content_type)
    logger.info("Downloaded %s (%d KB) as %s", urlparse(url).path, len(content) // 1024, doc_type)
    return await parse_bytes(content, doc_type)
