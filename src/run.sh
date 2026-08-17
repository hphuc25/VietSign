#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/backend"
exec .venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000