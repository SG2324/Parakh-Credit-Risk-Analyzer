#!/usr/bin/env bash
set -euo pipefail

export PARAKH_API_URL="http://127.0.0.1:8000"

uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

cleanup() {
  kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for FastAPI backend on 127.0.0.1:8000..."
python -c '
import time, urllib.request
for _ in range(60):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
            if r.status == 200:
                print("FastAPI backend is ready.")
                raise SystemExit(0)
    except Exception:
        time.sleep(0.5)
raise SystemExit("FastAPI backend failed to become ready in time.")
'

exec streamlit run app/frontend/app.py \
  --server.address 0.0.0.0 \
  --server.port "${PORT:-8501}" \
  --server.headless true \
  --browser.gatherUsageStats false
