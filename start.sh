#!/usr/bin/env bash
# Container start-up: get the model, start the backend, then the page. If either one dies, stop everything.
set -euo pipefail

python scripts/fetch_model.py

api_pid=""
ui_pid=""
stop_all() { kill $api_pid $ui_pid 2>/dev/null || true; }
trap stop_all EXIT
trap 'exit 143' TERM INT   # "docker stop"

# the backend listens only inside the container
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 &
api_pid=$!

echo "waiting for the backend..."
tries=0
until python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>/dev/null; do
    if ! kill -0 "$api_pid" 2>/dev/null; then
        echo "ERROR: the backend stopped during start-up" >&2
        exit 1
    fi
    tries=$((tries + 1))
    if [ "$tries" -ge 120 ]; then
        echo "ERROR: the backend did not answer /health in time" >&2
        exit 1
    fi
    sleep 1
done

API_URL=http://127.0.0.1:8000 python -m streamlit run streamlit_app.py \
    --server.address 0.0.0.0 --server.port 8501 --server.headless true &
ui_pid=$!

wait -n "$api_pid" "$ui_pid" || true
echo "ERROR: the backend or the page stopped; shutting down" >&2
exit 1
