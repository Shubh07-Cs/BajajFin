import httpx
import pytest
import respx

from app.core.config import settings

DOC_URL = "https://docs.example.com/policy.pdf?sig=abc"


@pytest.fixture
def mock_download(policy_pdf, monkeypatch):
    # Skip DNS for the SSRF check, serve the fake PDF.
    monkeypatch.setattr("app.services.document_parser._assert_public_host", lambda url: None)
    with respx.mock(assert_all_called=False) as router:
        route = router.get(url__startswith="https://docs.example.com/").mock(
            return_value=httpx.Response(200, content=policy_pdf, headers={"content-type": "application/pdf"})
        )
        yield route


def test_health(client):
    for path in ("/health", "/api/v1/health"):
        body = client.get(path).json()
        assert body["status"] in ("ok", "degraded") and "version" in body


def test_ui_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "PolicyLens" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/app.css").status_code == 200
    assert 'id="composer"' in r.text  # the tool is on the home page
    assert client.get("/static/chat.css").status_code == 200
    for page in ("/how-it-works", "/developers", "/static/site.js"):
        assert client.get(page).status_code == 200


def test_run_detailed(client, mock_download, fake_providers):
    r = client.post("/api/v1/hackrx/run", json={
        "documents": DOC_URL,
        "questions": ["What is the grace period for premium payment?", "Does it cover space travel?"],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    first, second = body["answers"]
    assert "thirty days" in first["answer"]
    assert first["confidence"] == "high"
    assert first["clauses"][0]["explanation"] == "Defines the grace period."
    assert first["clauses"][0]["page"] == 1
    assert first["clauses"][0]["cited"] is True
    assert second["confidence"] == "low"
    assert r.headers["X-Request-ID"]
    assert body["document_cached"] is False


def test_document_is_cached_between_requests(client, mock_download, fake_providers):
    payload = {"documents": DOC_URL, "questions": ["grace period?"]}
    client.delete("/api/v1/documents/cache")
    assert client.post("/api/v1/hackrx/run", json=payload).json()["document_cached"] is False
    embeds = fake_providers["embed"]
    assert client.post("/api/v1/hackrx/run", json=payload).json()["document_cached"] is True
    assert fake_providers["embed"] == embeds  # no re-embedding
    assert mock_download.call_count == 1
    assert len(client.get("/api/v1/documents").json()["documents"]) == 1


def test_simple_format_and_unprefixed_route(client, mock_download):
    r = client.post("/hackrx/run", json={
        "documents": DOC_URL, "questions": ["grace period?"], "response_format": "simple",
    })
    assert r.status_code == 200
    assert r.json() == {"answers": ["A grace period of thirty days is allowed."]}


def test_upload_endpoint(client, policy_pdf):
    r = client.post(
        "/api/v1/documents/upload",
        files={"file": ("policy.pdf", policy_pdf, "application/pdf")},
        data={"questions": ["What is the grace period?", "Maternity?"]},
    )
    assert r.status_code == 200, r.text
    assert len(r.json()["answers"]) == 2


def test_upload_accepts_json_array_questions(client, policy_pdf):
    r = client.post(
        "/api/v1/documents/upload",
        files={"file": ("policy.pdf", policy_pdf, "application/pdf")},
        data={"questions": '["grace period?", "maternity?"]'},
    )
    assert r.status_code == 200 and len(r.json()["answers"]) == 2


def test_validation_errors(client):
    assert client.post("/api/v1/hackrx/run", json={"documents": "ftp://x/a.pdf", "questions": ["q"]}).status_code == 422
    assert client.post("/api/v1/hackrx/run", json={"documents": DOC_URL, "questions": []}).status_code == 422
    assert client.post("/api/v1/hackrx/run", json={"documents": DOC_URL, "questions": ["  "]}).status_code == 422


def test_private_urls_are_blocked(client):
    r = client.post("/api/v1/hackrx/run", json={"documents": "http://127.0.0.1/secret.pdf", "questions": ["q"]})
    assert r.status_code == 400 and "private" in r.json()["detail"]


def test_unsupported_document(client, monkeypatch):
    monkeypatch.setattr("app.services.document_parser._assert_public_host", lambda url: None)
    with respx.mock:
        respx.get("https://docs.example.com/pic.png").mock(return_value=httpx.Response(200, content=b"\x89PNG..."))
        r = client.post("/api/v1/hackrx/run", json={"documents": "https://docs.example.com/pic.png", "questions": ["q"]})
    assert r.status_code == 415


def test_bearer_token_enforced_when_configured(client, monkeypatch, mock_download):
    monkeypatch.setattr(settings, "API_BEARER_TOKEN", "s3cret")
    payload = {"documents": DOC_URL, "questions": ["grace period?"]}
    assert client.post("/api/v1/hackrx/run", json=payload).status_code == 401
    assert client.post("/api/v1/hackrx/run", json=payload, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.post("/api/v1/hackrx/run", json=payload, headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200  # health stays public


def test_embedding_outage_falls_back_to_keywords(client, mock_download, monkeypatch):
    from app.services import query_service
    from app.services.http_client import ProviderError

    async def broken(*a, **k):
        raise ProviderError("down")

    monkeypatch.setattr(query_service, "embed_texts", broken)
    client.delete("/api/v1/documents/cache")
    r = client.post("/api/v1/hackrx/run", json={"documents": DOC_URL, "questions": ["grace period?"]})
    assert r.status_code == 200
    assert "keyword search was used" in r.json()["answers"][0]["decision_rationale"]


def test_download_404_message_is_helpful(client, monkeypatch):
    monkeypatch.setattr("app.services.document_parser._assert_public_host", lambda url: None)
    with respx.mock:
        respx.get("https://docs.example.com/gone.pdf").mock(return_value=httpx.Response(404))
        r = client.post("/api/v1/hackrx/run", json={"documents": "https://docs.example.com/gone.pdf", "questions": ["q"]})
    assert r.status_code == 400
    assert "not found" in r.json()["detail"] and "upload the file instead" in r.json()["detail"]


def test_share_page_link_is_explained(client, monkeypatch):
    monkeypatch.setattr("app.services.document_parser._assert_public_host", lambda url: None)
    with respx.mock:
        respx.get("https://drive.example.com/view").mock(
            return_value=httpx.Response(200, content=b"<!DOCTYPE html><html>viewer</html>", headers={"content-type": "text/html"}))
        r = client.post("/api/v1/hackrx/run", json={"documents": "https://drive.example.com/view", "questions": ["q"]})
    assert r.status_code == 415 and "web page, not a file" in r.json()["detail"]


def test_bundled_sample_policy_is_served_and_answerable(client):
    pdf = client.get("/static/samples/sample-health-policy.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    r = client.post("/api/v1/documents/upload",
                    files={"file": ("sample-health-policy.pdf", pdf.content, "application/pdf")},
                    data={"questions": ["What is the grace period for premium payment?"]})
    assert r.status_code == 200
    assert r.json()["answers"][0]["clauses"][0]["page"] == 1


def test_warnings_returned_when_search_degrades(client, mock_download, monkeypatch):
    from app.services import query_service
    from app.services.http_client import ProviderError

    async def broken(*a, **k):
        raise ProviderError("the API key is not valid.", "gemini", 400, True)

    monkeypatch.setattr(query_service, "embed_texts", broken)
    client.delete("/api/v1/documents/cache")
    body = client.post("/api/v1/hackrx/run", json={"documents": DOC_URL, "questions": ["grace period?"]}).json()
    assert body["warnings"] and "not valid" in body["warnings"][0]


def test_add_document_then_ask_by_id(client, policy_pdf, fake_providers):
    r = client.post("/api/v1/documents", files={"file": ("policy.pdf", policy_pdf, "application/pdf")})
    assert r.status_code == 200, r.text
    info = r.json()
    assert info["name"] == "policy.pdf" and info["pages"] == 3 and info["chunks"] >= 1 and info["warning"] is None
    llm_before = fake_providers["llm"]
    ask = client.post(f"/api/v1/documents/{info['id']}/ask", json={"questions": ["What is the grace period?"]})
    assert ask.status_code == 200
    assert "thirty days" in ask.json()["answers"][0]["answer"]
    assert fake_providers["llm"] == llm_before + 1
    # same file again is recognised
    again = client.post("/api/v1/documents", files={"file": ("copy.pdf", policy_pdf, "application/pdf")}).json()
    assert again["id"] == info["id"] and again["cached"] is True


def test_add_document_by_link(client, mock_download):
    r = client.post("/api/v1/documents", data={"url": DOC_URL})
    assert r.status_code == 200 and r.json()["name"] == "policy.pdf"


def test_add_document_needs_file_or_link(client):
    assert client.post("/api/v1/documents", data={}).status_code == 422
    assert client.post("/api/v1/documents", data={"url": "ftp://x/y.pdf"}).status_code == 422


def test_ask_unknown_document_gives_clear_404(client):
    r = client.post("/api/v1/documents/doesnotexist/ask", json={"questions": ["q"]})
    assert r.status_code == 404 and "Add it again" in r.json()["detail"]


def test_ask_validates_questions(client, policy_pdf):
    doc_id = client.post("/api/v1/documents", files={"file": ("p.pdf", policy_pdf, "application/pdf")}).json()["id"]
    assert client.post(f"/api/v1/documents/{doc_id}/ask", json={"questions": ["  "]}).status_code == 422
