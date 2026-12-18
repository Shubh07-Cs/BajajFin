import asyncio
import io

import pytest

from app.services.document_parser import DocumentError, detect_type, parse_bytes


def test_detect_pdf_by_magic_bytes_even_without_extension():
    assert detect_type(b"%PDF-1.7 ...", "https://x.com/download?id=1") == "pdf"


def test_detect_docx_eml_txt():
    assert detect_type(b"PK\x03\x04....", "file.docx") == "docx"
    assert detect_type(b"From: a@b.com\nSubject: hi\n\nbody", "mail.eml") == "eml"
    assert detect_type(b"hello", "notes.txt") == "txt"
    assert detect_type(b"From: a@b.com\nSubject: hi\n\nbody", "noext") == "eml"


def test_unsupported_type_raises_415():
    with pytest.raises(DocumentError) as err:
        detect_type(b"\x89PNG....", "image.png")
    assert err.value.status_code == 415


def test_parse_pdf_keeps_pages(policy_pdf):
    sections = asyncio.run(parse_bytes(policy_pdf, "pdf"))
    assert [s.page for s in sections] == [1, 2, 3]
    assert "grace period" in sections[0].text


def test_parse_docx_with_table():
    from docx import Document

    doc = Document()
    doc.add_heading("Benefits", level=1)
    doc.add_paragraph("Room rent is capped at 1% of Sum Insured.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Benefit", "Limit"
    table.cell(1, 0).text, table.cell(1, 1).text = "ICU", "2%"
    buf = io.BytesIO(); doc.save(buf)
    sections = asyncio.run(parse_bytes(buf.getvalue(), "docx"))
    text = "\n".join(s.text for s in sections)
    assert "1% of Sum Insured" in text and "ICU | 2%" in text


def test_parse_email():
    raw = b"From: hr@acme.com\nTo: me@acme.com\nSubject: Leave policy\n\nYou get 24 days of paid leave."
    sections = asyncio.run(parse_bytes(raw, "eml"))
    assert "Subject: Leave policy" in sections[0].text
    assert "24 days" in sections[0].text


def test_scanned_or_empty_pdf_gives_422():
    from reportlab.pdfgen import canvas
    buf = io.BytesIO(); c = canvas.Canvas(buf); c.showPage(); c.save()
    with pytest.raises(DocumentError) as err:
        asyncio.run(parse_bytes(buf.getvalue(), "pdf"))
    assert err.value.status_code == 422
