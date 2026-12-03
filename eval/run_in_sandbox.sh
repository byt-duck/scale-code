#!/usr/bin/env bash
# Run eval/run_eval.py inside the sandbox image.
#
# The container joins the internal Docker network "a4eval", which reaches only
# the model servers attached to it: no internet and no host services. It sees
# the repository read-only and one scratch work folder read-write.
#
# Usage: eval/run_in_sandbox.sh [run_eval.py arguments...]
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${EVAL_IMAGE:-scale-code-eval}"
WORK_DIR="${EVAL_WORK_DIR:-/mnt/scratch/chloe_wong/a4/evalwork}"
NETWORK="${EVAL_NETWORK:-a4eval}"

mkdir -p "$WORK_DIR/home"
docker run --rm \
    --network "$NETWORK" \
    --user "$(id -u):$(id -g)" \
    --env HOME=/work/home \
    --memory 32g \
    --pids-limit 4096 \
    --volume "$REPO_ROOT:/repo:ro" \
    --volume "$WORK_DIR:/work" \
    --workdir /work \
    "$IMAGE" \
    python /repo/eval/run_eval.py "$@"
