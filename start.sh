#!/usr/bin/env sh
set -eu

# Run the FastAPI backend internally on port 8000 (not exposed publicly).
uvicorn app.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

cleanup() {
    kill "$API_PID" 2>/dev/null || true
    wait "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Wait briefly for FastAPI /health before starting Streamlit.
python - <<'PY'
import time
import urllib.request

url = "http://127.0.0.1:8000/health"
for _ in range(40):
    try:
        with urllib.request.urlopen(url, timeout=1) as resp:
            if resp.status == 200:
                break
    except Exception:
        time.sleep(0.5)
PY

# Launch Streamlit on the platform-expected port (7860 on Hugging Face Spaces).
export API_BASE_URL="${API_BASE_URL:-http://127.0.0.1:8000}"
exec streamlit run ui/streamlit_app.py \
    --server.address=0.0.0.0 \
    --server.port="${PORT:-7860}" \
    --server.headless=true \
    --browser.gatherUsageStats=false
