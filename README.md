# scale-code

A minimal coding-agent harness backed by NVIDIA Nemotron 3 Nano and served locally with vLLM's Anthropic-compatible Messages API.

## Layout

```text
scale-code/
├── bin/
│   └── scale-code
├── harness/
│   ├── agent_loop.py
│   ├── agent_memory.py
│   ├── agent_tools.py
│   └── chat_with_nemotron.sh
├── starter/
│   └── baseline_agent_loop.py
├── vllm/
│   ├── .env.vllm
│   ├── start_vllm.sh
│   ├── stop_vllm.sh
│   ├── smoke_test_vllm.py
│   └── VLLM_SETUP_LOG.md
└── requirements.txt
```

The model checkpoint and Python virtual environment are intentionally not stored in Git.

## Prerequisites

- Linux with Docker and the NVIDIA Container Toolkit
- An NVIDIA GPU with enough memory for the selected checkpoint
- The `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` checkpoint downloaded locally
- Python 3.10 or newer

The included server configuration expects the checkpoint at:

```text
/mnt/scratch/ckpt/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
```

Change `MODEL_DIR` in `vllm/start_vllm.sh` if your checkpoint is elsewhere.

## Create the client environment

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The virtual environment contains the Anthropic client plus the CPU-only
embedding runtime used for project-memory retrieval. vLLM itself runs in
Docker, and the H100 remains dedicated to vLLM.

Download the pinned embedding checkpoint once:

```bash
hf download BAAI/bge-small-en-v1.5 \
  1_Pooling/config.json config.json config_sentence_transformers.json \
  model.safetensors modules.json sentence_bert_config.json \
  special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt \
  --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  --local-dir /mnt/scratch/ckpt/BAAI-bge-small-en-v1.5
```

## Install the `scale-code` command

From the repository root, link the version-controlled command into a directory on your `PATH`:

```bash
ln -s "$(pwd)/bin/scale-code" "$HOME/.local/bin/scale-code"
```

This machine already includes `$HOME/.local/bin` on `PATH`. In a shell that has cached command lookups, run `hash -r` once after installation.

You can then launch the agent from any directory:

```bash
cd /path/to/a/project
scale-code
```

The directory where you invoke `scale-code` becomes the agent's working directory. The command does not need the virtual environment to be activated because its launcher selects the repository's `.venv` directly.

Persistent project memory is enabled only when this directory is the root of a
Git repository. The agent stores canonical, cited records in the Git-tracked
`mem/` directory and keeps its rebuildable SQLite search index inside Git's
private metadata directory. `mem/MEMORY.md` is generated; use the agent's
memory tools instead of editing it directly.

Memory retrieval combines SQLite full-text search with semantic embeddings
from `BAAI/bge-small-en-v1.5`. The pinned model is expected at:

```text
/mnt/scratch/ckpt/BAAI-bge-small-en-v1.5
```

If the embedding model cannot load, the harness reports the problem and falls
back to lexical search for that process.

## Start vLLM

```bash
cd vllm
./start_vllm.sh
```

The server uses GPU 0, exposes the API only at `http://127.0.0.1:8000`, and serves the checkpoint under the model alias `model`.

Check startup progress with:

```bash
docker logs --follow nemotron-vllm
```

## Validate the API

From the repository root:

```bash
./.venv/bin/python ./vllm/smoke_test_vllm.py
```

This checks ordinary chat and a complete structured tool-call round trip through the Anthropic-compatible endpoint.

## Chat with the coding agent

```bash
./harness/chat_with_nemotron.sh
```

The launcher selects `.venv/bin/python` and loads `vllm/.env.vllm` automatically. Manual virtual-environment activation is not required.

## Stop vLLM

```bash
cd vllm
./stop_vllm.sh
```

The Docker image, checkpoint, and compilation-cache volume are preserved.

## Security warning

The harness executes model-generated shell commands with `shell=True`. Its small string denylist is not a security boundary. Run it only inside a disposable directory, container, VM, or other environment where unintended commands cannot damage important data or expose credentials.

## Detailed setup record

See [`vllm/VLLM_SETUP_LOG.md`](vllm/VLLM_SETUP_LOG.md) for the exact machine configuration, Docker image digest, launch decisions, commands, and validation results from the original setup.
