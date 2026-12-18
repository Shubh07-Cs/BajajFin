# Intelligent Query–Retrieval System (HackRx / Bajaj Finserv)

An API that reads a document (an insurance policy, contract, HR handbook or email) and answers
natural-language questions about it. It explains each answer and cites the clauses it used, with page numbers.

Built with FastAPI and Gemini, with OpenAI and DeepSeek as optional providers.

## Features

- **Formats:** PDF (including tables), DOCX (paragraphs and tables), EML emails, and TXT/Markdown. The file type is detected from the file's bytes, so URLs without an extension still work.
- **Hybrid retrieval:** semantic vector search is combined with BM25 keyword search. This catches exact terms like "grace period" or "PED" that embeddings alone can miss.
- **Explainable answers:** each answer comes with a confidence level, a rationale and the supporting clauses. Each clause has its page number, a relevance score and the reason it was cited.
- **One LLM call per question:** questions are answered in parallel, so a 5-question request takes about as long as a 1-question request.
- **Per-document index and cache:** each document gets its own index, so answers never mix in text from another document. A repeated URL is answered from the cache without being downloaded or embedded again.
- **Resilient:** calls are retried on rate limits. The app falls back to a second LLM provider if the first one fails, and to keyword-only search if embeddings are down.
- **Two response formats:** `detailed` (the default) or `simple`, which returns a plain list of answer strings.
- **PolicyLens website** at `/`: a landing page plus a workspace to paste a link or drop a file, ask several questions, and read answers with the cited sentence highlighted. It also keeps recent runs, lets you copy answers, downloads a Markdown or JSON report, and supports dark mode and mobile.
- **File upload endpoint** for sending a file directly instead of a link.
- **Optional bearer-token auth**, an SSRF guard that blocks private-network URLs, size limits, request IDs and timing headers.

## Quick start

```bash
python -m venv venv && venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env                               # macOS/Linux: cp; then set GEMINI_API_KEY
uvicorn app.main:app --reload
```

On Windows, `run-local.bat` does all of the above.

Then open:

- http://localhost:8000/ for the tool itself (how-it-works and API pages are linked in the header)
- http://localhost:8000/docs for the interactive API docs

With Docker: `test-docker.bat`, or `docker build -t bajajfin-app . && docker run -p 8000:8000 --env-file .env bajajfin-app`.

## API

### `POST /api/v1/hackrx/run`

`POST /hackrx/run` is also accepted.

```json
{
  "documents": "https://example.com/policy.pdf",
  "questions": ["What is the grace period for premium payment?"],
  "response_format": "detailed"
}
```

Response (`detailed`):

```json
{
  "answers": [
    {
      "answer": "A grace period of thirty days is provided for premium payment after the due date.",
      "confidence": "high",
      "decision_rationale": "The premium payment clause defines the grace period explicitly.",
      "clauses": [
        { "text": "…", "page": 4, "score": 0.97, "explanation": "Defines the grace period." }
      ]
    }
  ],
  "processing_time_ms": 4210,
  "document_cached": false
}
```

With `"response_format": "simple"` the response is `{"answers": ["…", "…"]}`.

### `POST /api/v1/documents/upload`

Send multipart form data with a `file` field and a `questions` field. You can repeat the `questions` field, or send one JSON array string.

```bash
curl -F file=@policy.pdf -F "questions=Is maternity covered?" -F "questions=What is the PED waiting period?" \
     http://localhost:8000/api/v1/documents/upload
```

### Other endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Status, configured providers and any config problems |
| GET | `/api/v1/documents` | List cached document indexes |
| DELETE | `/api/v1/documents/cache` | Clear the cache |

If `API_BEARER_TOKEN` is set, every endpoint except `/health` and `/` needs an `Authorization: Bearer <token>` header.

## Configuration

All settings are environment variables; see `.env.example`. The main ones:

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | – | Enough on its own: covers both answers and embeddings |
| `DEFAULT_LLM_PROVIDER` | `gemini` | `gemini`, `openai` or `deepseek` |
| `DEFAULT_EMBEDDING_PROVIDER` | `gemini` | `gemini` or `openai` |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | Fast answer model |
| `GEMINI_FALLBACK_MODELS` | `gemini-flash-latest` | Tried in order when the main model is busy or slow |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | |
| `API_BEARER_TOKEN` | empty | Turns on auth when set |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 220 / 40 | Measured in words |
| `TOP_K_RESULTS` / `CONTEXT_CHUNKS` | 6 / 6 | Clauses returned / passages sent to the LLM |
| `HYBRID_ALPHA` | 0.6 | 1.0 is vectors only, 0.0 is keywords only |
| `MAX_CONCURRENCY` | 8 | Maximum parallel provider calls |
| `DOCUMENT_CACHE_SIZE` | 20 | Number of documents kept indexed in memory |

## How it works

```
URL / upload → download (size cap, SSRF check) → parse (page-tagged sections)
  → sentence-aware chunks with overlap → batch embeddings (Gemini, 100 per call)
  → per-document index: vectors + BM25  ── cached by URL / file hash
question → embed → hybrid search (top-k) → one JSON-mode LLM call
  → answer + confidence + rationale + cited clauses (page, score, reason)
```

## Project layout

```
app/
  main.py                  app factory, middleware, web UI route
  api/endpoints.py         routes, auth, error mapping
  core/config.py           every setting, read from env
  models/schemas.py        request / response models
  services/
    document_parser.py     download + PDF/DOCX/EML/TXT parsing
    chunker.py             sentence-aware chunking with page tracking
    embedding_engine.py    Gemini / OpenAI embeddings (batched, cached)
    vector_search.py       per-document hybrid index (cosine + BM25)
    llm_service.py         prompt, provider calls, JSON parsing, fallback
    query_service.py       pipeline orchestration + document cache
    http_client.py         shared HTTP client, retries, concurrency cap
  static/index.html        web UI
tests/                     offline test suite (providers are mocked)
scripts/smoke_test.py      end-to-end check against a running server
```

## Checking your Gemini key

```bash
python scripts/check_gemini.py
```

This checks that the key is set and valid, that both models are available, and that it can make a real answer and a real embedding. Each failed check says what to do in plain words. The website's status badge runs a lighter version of the same check when the page loads.

To get a free key, go to https://aistudio.google.com/apikey, create a key, and put it in `.env` as `GEMINI_API_KEY=...`. Then restart the server.

## Tests

```bash
pytest                                   # offline: no API keys or network needed
python scripts/smoke_test.py             # live: uploads the bundled sample policy to a running server
```
