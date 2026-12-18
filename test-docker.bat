@echo off
echo Building Docker image...
docker build -t bajajfin-app . || exit /b 1

echo Starting container on http://localhost:8000 (Ctrl+C to stop)
echo   Web UI:   http://localhost:8000/
echo   API docs: http://localhost:8000/docs
docker run --rm -p 8000:8000 --env-file .env bajajfin-app
