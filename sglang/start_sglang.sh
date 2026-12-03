#!/usr/bin/env bash
set -euo pipefail

# Config B: the same deployment as vllm/start_vllm.sh, served by SGLang.
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SGLANG_ENV="${SGLANG_ENV:-/mnt/scratch/chloe_wong/envs/sglang}"
MODEL_DIR="${MODEL_DIR:-/mnt/scratch/ckpt/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}"
GPU_ID="${SGLANG_GPU_ID:-1}"
HOST_PORT="${SGLANG_PORT:-8001}"
MAX_RUNNING="${SGLANG_MAX_RUNNING_REQUESTS:-8}"
# Extra SGLang flags for single-change experiments. Empty for config B.
read -r -a EXTRA_ARGS <<< "${SGLANG_EXTRA_ARGS:-}"
LOG_DIR="${SGLANG_LOG_DIR:-$REPO_ROOT/starter/logs/B}"
PID_FILE="$LOG_DIR/sglang.pid"
# The host driver (R550) predates the CUDA runtime in the SGLang wheels, so
# load NVIDIA forward-compatibility libraries first (same idea as
# VLLM_ENABLE_CUDA_COMPATIBILITY=1 in the vLLM image).
CUDA_COMPAT_DIR="${CUDA_COMPAT_DIR:-$HOME/cuda-compat/x/usr/local/cuda-13.0/compat}"

# sgl_kernel needs libnuma.so.1, which this host lacks. It is extracted from the
# Debian libnuma1 package into a private folder (apt-get download + dpkg -x).
SYSLIB_DIR="${SGLANG_SYSLIB_DIR:-/mnt/scratch/chloe_wong/envs/sglang-syslibs/usr/lib/x86_64-linux-gnu}"

mkdir -p "$LOG_DIR"
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "SGLang already running with PID $(cat "$PID_FILE"). Run sglang/stop_sglang.sh first."
    exit 1
fi

if [[ -d "$CUDA_COMPAT_DIR" && "${SGLANG_USE_CUDA_COMPAT:-1}" == "1" ]]; then
    export LD_LIBRARY_PATH="$CUDA_COMPAT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -d "$SYSLIB_DIR" ]]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$SYSLIB_DIR"
fi
# FlashInfer compiles a few kernels on first use; it needs ninja (installed in
# the SGLang environment) and nvcc from the host CUDA toolkit.
export PATH="$SGLANG_ENV/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-/mnt/scratch/chloe_wong/envs/flashinfer-cache}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

nohup "$SGLANG_ENV/bin/python" -m sglang.launch_server \
    --model-path "$MODEL_DIR" \
    --served-model-name model \
    --host 127.0.0.1 \
    --port "$HOST_PORT" \
    --tp 1 \
    --context-length 32768 \
    --max-running-requests "$MAX_RUNNING" \
    --mem-fraction-static 0.90 \
    --trust-remote-code \
    --attention-backend flashinfer \
    --tool-call-parser qwen3_coder \
    --reasoning-parser nemotron_3 \
    "${EXTRA_ARGS[@]}" \
    > "$LOG_DIR/server.log" 2>&1 &
echo $! > "$PID_FILE"

echo "Started SGLang (PID $(cat "$PID_FILE")) on GPU $GPU_ID."
echo "Maximum running requests: $MAX_RUNNING"
echo "Follow startup with: tail -f $LOG_DIR/server.log"
echo "The local API will be available at http://127.0.0.1:$HOST_PORT"
