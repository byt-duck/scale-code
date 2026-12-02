#!/usr/bin/env bash
# Wait for a server to pass /health, replay one recorded request as a check,
# then run a measured sweep. Usage: sweep_when_ready.sh LABEL PORT RATE [RATE ...]
set -euo pipefail
STARTER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$STARTER_DIR/.." && pwd)"
LABEL="$1"; PORT="$2"; shift 2
LOG_DIR="$STARTER_DIR/logs/$LABEL"
mkdir -p "$LOG_DIR"
for _ in $(seq 1 120); do
    curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null && break
    sleep 10
done
curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server on $PORT never became healthy" >&2; exit 1; }
"$REPO_ROOT/.venv/bin/python" "$STARTER_DIR/check_server.py" --url "http://127.0.0.1:$PORT/v1" > "$LOG_DIR/check.json"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$LOG_DIR/nvidia_smi.txt"
BENCHMARK_URL="http://127.0.0.1:$PORT/v1" "$STARTER_DIR/run_loads.sh" measure "$LABEL" "$@"
