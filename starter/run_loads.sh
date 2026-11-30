#!/usr/bin/env bash
set -euo pipefail

STARTER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$STARTER_DIR/.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
BENCHMARK_URL="${BENCHMARK_URL:-http://127.0.0.1:8000/v1}"
REQUESTS_FILE="${REQUESTS_FILE:-$STARTER_DIR/requests.jsonl}"
MODEL_ID="${MODEL_ID:-model}"

usage() {
    echo "Usage: $0 scan|measure LABEL RATE [RATE ...]" >&2
    echo "Example scan:    $0 scan A 0.2 0.4 0.6 0.8 1.0 1.2 1.4 1.6 1.8 2.0" >&2
    echo "Example measure: $0 measure A 0.4 0.6 0.8 1.0 1.2 1.4 1.6 1.8 2.0" >&2
    exit 2
}

[[ $# -ge 3 ]] || usage
MODE="$1"
LABEL="$2"
shift 2

[[ "$LABEL" =~ ^[A-Za-z0-9_-]+$ ]] || {
    echo "LABEL may contain only letters, numbers, underscores, and hyphens" >&2
    exit 2
}
[[ -s "$REQUESTS_FILE" ]] || {
    echo "Missing workload: $REQUESTS_FILE" >&2
    echo "Run: $PYTHON $STARTER_DIR/capture_workload.py --fresh" >&2
    exit 1
}

EXTRA_ARGS=()
case "$MODE" in
    scan)
        OUTPUT_DIR="$STARTER_DIR/scan"
        EXTRA_ARGS=(--duration 30 --num-requests 50)
        ;;
    measure)
        [[ $# -ge 5 ]] || {
            echo "A measured sweep requires at least five rates" >&2
            exit 2
        }
        OUTPUT_DIR="$STARTER_DIR/results"
        ;;
    *) usage ;;
esac

mkdir -p "$OUTPUT_DIR"
for RATE in "$@"; do
    RATE_NAME="${RATE//./p}"
    "$PYTHON" "$STARTER_DIR/loadgen.py" \
        --url "$BENCHMARK_URL" \
        --requests "$REQUESTS_FILE" \
        --model "$MODEL_ID" \
        --rate "$RATE" \
        --arrival poisson \
        --seed 0 \
        --out "$OUTPUT_DIR/${LABEL}_rate${RATE_NAME}.csv" \
        "${EXTRA_ARGS[@]}"
done
