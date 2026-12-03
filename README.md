# scale-code

A minimal coding-agent harness backed by NVIDIA Nemotron 3 Nano and served locally with vLLM's Anthropic-compatible Messages API.

## Layout

```text
scale-code/
├── bin/
│   └── scale-code
├── harness/
│   ├── agent_loop.py
│   ├── agent_context.py
│   ├── agent_memory.py
│   ├── agent_tools.py
│   ├── tui.py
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

The virtual environment contains the Anthropic client and the small utilities
used by the harness. vLLM itself runs in Docker.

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
`mem/` directory. `mem/MEMORY.md` is a bounded catalog containing memory IDs,
subjects, and claims; use the agent's memory tools instead of editing it or the
record files directly. `get_memory` fetches a complete cited record by ID, and
the lightweight `search_memory` tool provides deterministic lexical lookup
when the bounded catalog does not identify the needed entry.

Deleting a memory physically removes its JSON record and regenerates the
catalog. Git remains the audit and recovery mechanism: a committed deletion
retains the prior record in history, merges normally against an unchanged
copy, and produces Git's standard modify/delete conflict against a competing
edit. No memory database or merge-to-main hook is created. A worktree-specific
lock under Git's private metadata coordinates concurrent record writes.

The system context is assembled by `harness/agent_context.py`. At session
startup it constructs the stable workspace, environment, tool, operating, and
documentation instructions and injects one validated `mem/MEMORY.md` snapshot.
That complete system prompt is cached byte-for-byte for the session and resent
with each stateless API request. Later additions, updates, invalidations, and
deletions are communicated through compact `<project-memory-event>` messages
in the conversation trace; the on-disk catalog is still refreshed for future
sessions. The cached prompt is also used by the context-window estimator.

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
scale-code
```

The command opens the Rich terminal interface with a live tool trace, rendered
Markdown answers, completion status, and transcript saving. Type `:help` inside
the interface to see local commands. Use `scale-code --plain` for the original
minimal prompt.

The launcher selects `.venv/bin/python` and loads `vllm/.env.vllm`
automatically. Manual virtual-environment activation is not required.

For a presentation-ready walkthrough, see [`docs/DEMO.md`](docs/DEMO.md).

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
