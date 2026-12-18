@echo off
REM Creates a virtualenv on first run, installs deps and starts the dev server.
if not exist venv (
  python -m venv venv || exit /b 1
)
call venv\Scripts\activate
pip install -q -r requirements-dev.txt || exit /b 1
if not exist .env (
  copy .env.example .env >nul
  echo Created .env from .env.example - add your GEMINI_API_KEY, then run this again.
  exit /b 1
)
uvicorn app.main:app --reload --port 8000
