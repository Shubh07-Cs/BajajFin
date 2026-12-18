"""End-to-end check against a running server, using the bundled sample policy.

    python scripts/smoke_test.py                       # http://localhost:8000
    python scripts/smoke_test.py https://your-app.up.railway.app

Set API_BEARER_TOKEN in the environment if the server requires it.
Uses real AI calls, so it also proves your API key works.
"""

import os
import sys
import time

import httpx

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
TOKEN = os.getenv("API_BEARER_TOKEN")
QUESTIONS = [
    "What is the grace period for premium payment?",
    "What is the waiting period for pre-existing diseases to be covered?",
    "Does this policy cover maternity expenses, and what are the conditions?",
    "What is the waiting period for cataract surgery?",
    "Are the medical expenses for an organ donor covered?",
]


def main() -> int:
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    health = httpx.get(f"{BASE}/health", params={"check": "providers"}, timeout=30).json()
    print("Health:", health["status"])
    for problem in health.get("problems", []):
        print("  Problem:", problem)

    pdf = httpx.get(f"{BASE}/static/samples/sample-health-policy.pdf", timeout=30).content
    for attempt in ("first", "cached"):
        started = time.time()
        r = httpx.post(
            f"{BASE}/api/v1/documents/upload",
            files={"file": ("sample-health-policy.pdf", pdf, "application/pdf")},
            data={"questions": QUESTIONS},
            headers=headers,
            timeout=300,
        )
        if r.status_code != 200:
            print(f"\nFAILED (HTTP {r.status_code}): {r.json().get('detail', r.text)}")
            return 1
        body = r.json()
        print(f"\n=== {attempt} run: {time.time() - started:.1f}s (cached={body.get('document_cached')}) ===")
        for w in body.get("warnings", []):
            print("Warning:", w)
        if attempt == "first":
            for q, a in zip(QUESTIONS, body["answers"]):
                pages = sorted({c.get("page") for c in a["clauses"] if c.get("cited")})
                print(f"\nQ: {q}\nA: {a['answer']}\n   confidence={a.get('confidence')} cited pages={pages}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
