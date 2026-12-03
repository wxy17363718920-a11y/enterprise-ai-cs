#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
docker compose up -d
lsof -ti :8000 | xargs kill -9 2>/dev/null || true
PYTHONPATH=. python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
