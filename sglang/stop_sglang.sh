#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="${SGLANG_LOG_DIR:-$REPO_ROOT/starter/logs/B}/sglang.pid"

if [[ ! -f "$PID_FILE" ]]; then
    echo "No SGLang PID file at $PID_FILE."
    exit 0
fi
PID="$(cat "$PID_FILE")"
if kill -0 "$PID" 2>/dev/null; then
    # launch_server is the parent of its scheduler and tokenizer workers.
    pkill -TERM -P "$PID" 2>/dev/null || true
    kill -TERM "$PID"
    echo "Stopped SGLang (PID $PID)."
else
    echo "SGLang (PID $PID) is not running."
fi
rm -f "$PID_FILE"
