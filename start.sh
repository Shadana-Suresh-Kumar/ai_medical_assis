#!/usr/bin/env bash
set -euo pipefail

API_HOST="127.0.0.1"
API_PORT="8000"
STREAMLIT_PORT="${PORT:-7860}"
API_HEALTH_URL="http://${API_HOST}:${API_PORT}/health"

API_PID=""
STREAMLIT_PID=""

cleanup() {
    local code=$?
    trap - INT TERM EXIT
    if [[ -n "$STREAMLIT_PID" ]] && kill -0 "$STREAMLIT_PID" 2>/dev/null; then
        kill "$STREAMLIT_PID" 2>/dev/null || true
    fi
    if [[ -n "$API_PID" ]] && kill -0 "$API_PID" 2>/dev/null; then
        kill "$API_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    exit "$code"
}
trap cleanup INT TERM EXIT

echo "[start.sh] Starting FastAPI backend on ${API_HOST}:${API_PORT}..."
uvicorn api.app:app --host "$API_HOST" --port "$API_PORT" &
API_PID=$!

echo "[start.sh] Waiting for FastAPI health check at ${API_HEALTH_URL}..."
ready=0
for i in $(seq 1 120); do
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "[start.sh] ERROR: FastAPI process exited unexpectedly during startup." >&2
        wait "$API_PID" || true
        exit 1
    fi
    if python -c "import urllib.request; urllib.request.urlopen('${API_HEALTH_URL}', timeout=2).read()" >/dev/null 2>&1; then
        echo "[start.sh] FastAPI backend is ready (${i}s)."
        ready=1
        break
    fi
    sleep 1
done

if [[ "$ready" -ne 1 ]]; then
    echo "[start.sh] ERROR: FastAPI backend failed to become ready within 120s." >&2
    exit 1
fi

echo "[start.sh] Starting Streamlit frontend on 0.0.0.0:${STREAMLIT_PORT}..."
streamlit run frontend/app.py \
    --server.address 0.0.0.0 \
    --server.port "$STREAMLIT_PORT" \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false &
STREAMLIT_PID=$!

if wait -n "$API_PID" "$STREAMLIT_PID"; then
    EXIT_CODE=0
else
    EXIT_CODE=$?
fi
echo "[start.sh] A child process exited with status ${EXIT_CODE}; shutting down." >&2
exit "$EXIT_CODE"
