"""Check that your Gemini API key and models work.

Run from the project folder (or from inside scripts/):
    python scripts/check_gemini.py

Reads GEMINI_API_KEY from .env, never prints the full key, and makes one tiny
answer per answer model plus one tiny embedding (negligible free-tier quota).
"""

import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.disable(logging.WARNING)  # keep raw API errors out of the report

from app.core.config import settings  # noqa: E402
from app.services import diagnostics  # noqa: E402
from app.services.http_client import close_client  # noqa: E402


async def main() -> int:
    settings.REQUEST_TIMEOUT_SECONDS = 25
    print(f"Answer model:  {settings.GEMINI_CHAT_MODEL}")
    print(f"Backup models: {', '.join(settings.GEMINI_FALLBACK_MODELS) or 'none'}")
    print(f"Search model:  {settings.GEMINI_EMBED_MODEL}\n")
    try:
        steps = await diagnostics.check_gemini(full=True, progress=lambda m: print("  " + m, flush=True))
    finally:
        await close_client()
    print()
    for step in steps:
        mark = "OK  " if step["ok"] else ("WARN" if step.get("optional") else "FAIL")
        print(f"[{mark}] {step['check']}")
        if step["detail"]:
            print(f"       {step['detail']}")
    ok = diagnostics.overall_ok(steps)
    print("\nYour Gemini setup works." if ok else "\nFix the first FAIL above, then run this again.")
    if ok and any(not s["ok"] for s in steps):
        print("(A backup model had a problem, but the main one works, so answers will still come through.)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
