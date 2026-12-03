#!/usr/bin/env python3
import json
import math
import os
import re
import uuid
from pathlib import Path

try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    pass

from anthropic import Anthropic
from dotenv import load_dotenv

if __package__:
    from .agent_memory import MemoryManager
    from .agent_tools import TOOLS, build_tool_handlers, check_permission
else:
    from agent_memory import MemoryManager
    from agent_tools import TOOLS, build_tool_handlers, check_permission

# Load the local vLLM client settings. The launcher supplies DOTENV_PATH, while
# the default makes `python harness/agent_loop.py` work directly as well.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOTENV_PATH = PROJECT_ROOT / "vllm" / ".env.vllm"
dotenv_path = Path(os.environ.get("DOTENV_PATH", DEFAULT_DOTENV_PATH))

if not dotenv_path.is_file():
    raise RuntimeError(
        f"Configuration file not found: {dotenv_path}. "
        "Set DOTENV_PATH or create vllm/.env.vllm."
    )

load_dotenv(dotenv_path=dotenv_path, override=True)
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

WORKDIR = Path.cwd()
TOOL_HANDLERS = build_tool_handlers(WORKDIR)
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.getenv("MODEL_ID")
if not MODEL:
    raise RuntimeError(f"MODEL_ID is missing from {dotenv_path}")

MEMORY = MemoryManager(WORKDIR, client=client, model=MODEL)
TOOLS = TOOLS + MEMORY.tools
TOOL_HANDLERS.update(MEMORY.handlers())

ENVIRONMENT_PROMPT = (
    "Windows: the bash tool runs through cmd.exe; use cmd.exe syntax, not Unix "
    "Bash or PowerShell syntax, and prefer dedicated file tools for file operations"
    if os.name == "nt"
    else "Unix-like: the bash tool runs the system shell"
)

BASE_SYSTEM = (
    f"You are a coding agent at {WORKDIR}. Environment: {ENVIRONMENT_PROMPT}. "
    "Use tools to solve tasks. Act, don't explain. Older tool outputs may be "
    "compacted into files under .scale-code/tool-results. When you need a "
    "compacted result, retrieve only the relevant lines with read_file using "
    "offset and limit, or search the referenced file with bash."
)

MEMORY_SYSTEM = (
    " Project memory is Git-tracked under mem/. MEMORY.md is a generated "
    "summary: do not edit it or mem/records directly. Use store_memory only "
    "for durable, actionable, code-specific facts and cite the repository "
    "evidence supporting every fact. Use search_memory for details, "
    "update_memory when a fact changes, and delete_memory when current code "
    "no longer supports it."
)


def build_system_prompt() -> str:
    if not MEMORY.enabled:
        return BASE_SYSTEM
    summary = MEMORY.summary()
    if not summary:
        return BASE_SYSTEM + MEMORY_SYSTEM
    return BASE_SYSTEM + MEMORY_SYSTEM + "\n\n" + summary


# -- Context-window-driven microcompaction --

MODEL_CONTEXT_TOKENS = int(os.environ.get("MODEL_CONTEXT_TOKENS", "32768"))
MAX_OUTPUT_TOKENS = int(os.environ.get("AGENT_MAX_OUTPUT_TOKENS", "8000"))
INPUT_TOKEN_BUDGET = MODEL_CONTEXT_TOKENS - MAX_OUTPUT_TOKENS
if INPUT_TOKEN_BUDGET <= 0:
    raise RuntimeError("MODEL_CONTEXT_TOKENS must exceed AGENT_MAX_OUTPUT_TOKENS")

# Trigger and target are based on the available input budget after reserving the
# model's maximum response. They can be overridden without changing this file.
COMPACTION_TRIGGER_TOKENS = int(os.environ.get(
    "COMPACTION_TRIGGER_TOKENS", str(int(INPUT_TOKEN_BUDGET * 0.85))
))
COMPACTION_TARGET_TOKENS = int(os.environ.get(
    "COMPACTION_TARGET_TOKENS", str(int(INPUT_TOKEN_BUDGET * 0.70))
))
RECENT_TOOL_RESULT_MESSAGES = int(os.environ.get(
    "RECENT_TOOL_RESULT_MESSAGES", "2"
))
CHARS_PER_TOKEN_ESTIMATE = float(os.environ.get(
    "CHARS_PER_TOKEN_ESTIMATE", "3.0"
))

if not 0 < COMPACTION_TARGET_TOKENS < COMPACTION_TRIGGER_TOKENS <= INPUT_TOKEN_BUDGET:
    raise RuntimeError(
        "Expected 0 < COMPACTION_TARGET_TOKENS < COMPACTION_TRIGGER_TOKENS "
        "<= MODEL_CONTEXT_TOKENS - AGENT_MAX_OUTPUT_TOKENS"
    )
if RECENT_TOOL_RESULT_MESSAGES < 0 or CHARS_PER_TOKEN_ESTIMATE <= 0:
    raise RuntimeError("Invalid microcompaction configuration")

SESSION_ID = uuid.uuid4().hex[:12]
TOOL_RESULT_DIR = WORKDIR / ".scale-code" / "tool-results" / SESSION_ID
COMPACTED_TOOL_RESULTS: set[str] = set()


# -- Context compaction --

def to_plain_data(value):
    """Convert SDK response objects into JSON-serializable request data."""
    if hasattr(value, "model_dump"):
        return to_plain_data(value.model_dump())
    if isinstance(value, dict):
        return {key: to_plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_data(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def estimate_request_tokens(messages: list, system_prompt: str) -> int:
    """Conservatively estimate the next request's input-token usage."""
    request = {
        "system": system_prompt,
        "messages": to_plain_data(messages),
        "tools": TOOLS,
    }
    serialized = json.dumps(
        request, ensure_ascii=False, separators=(",", ":")
    )
    # Allow for chat-template and protocol overhead that is not represented
    # directly in the serialized request.
    return math.ceil(len(serialized) / CHARS_PER_TOKEN_ESTIMATE) + 256


def tool_result_text(content) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(to_plain_data(content), ensure_ascii=False, indent=2)


def store_tool_result(block: dict) -> str:
    """Persist a complete result and replace it with a small file reference."""
    tool_use_id = str(block.get("tool_use_id") or "unknown")
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", tool_use_id)[:80]
    sequence = len(COMPACTED_TOOL_RESULTS) + 1
    path = TOOL_RESULT_DIR / f"{sequence:04d}_{safe_id}.txt"
    text = tool_result_text(block.get("content", ""))

    TOOL_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)

    relative_path = path.relative_to(WORKDIR).as_posix()
    line_count = len(text.splitlines())
    block["content"] = (
        "[Tool output compacted because the context window approached its "
        "limit.]\n"
        f"Full output: {relative_path}\n"
        f"Original size: {len(text)} characters, {line_count} lines.\n"
        "Retrieve only the relevant portion with read_file(path=..., "
        "offset=..., limit=...), or search the file with bash using rg."
    )
    COMPACTED_TOOL_RESULTS.add(tool_use_id)
    return relative_path


def inline_tool_results(messages: list) -> tuple[list, list[int]]:
    """Return uncompacted result blocks and their containing message indexes."""
    locations = []
    result_message_indexes = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue

        message_has_result = False
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            tool_use_id = str(block.get("tool_use_id") or "unknown")
            if tool_use_id in COMPACTED_TOOL_RESULTS:
                continue
            locations.append((message_index, block))
            message_has_result = True
        if message_has_result:
            result_message_indexes.append(message_index)
    return locations, result_message_indexes


def compact_context_if_needed(messages: list, system_prompt: str) -> int:
    """Compact old tool results only when total context nears its budget."""
    before = estimate_request_tokens(messages, system_prompt)
    if before < COMPACTION_TRIGGER_TOKENS:
        return 0

    locations, result_message_indexes = inline_tool_results(messages)
    if not locations:
        return 0

    if RECENT_TOOL_RESULT_MESSAGES:
        protected_indexes = set(
            result_message_indexes[-RECENT_TOOL_RESULT_MESSAGES:]
        )
    else:
        protected_indexes = set()

    old_locations = [
        location for location in locations
        if location[0] not in protected_indexes
    ]
    recent_locations = [
        location for location in locations
        if location[0] in protected_indexes
    ]

    compacted_paths = []
    after = before
    for _, block in old_locations:
        if after <= COMPACTION_TARGET_TOKENS:
            break
        compacted_paths.append(store_tool_result(block))
        after = estimate_request_tokens(messages, system_prompt)

    # Recent results normally stay inline. If the request would otherwise
    # exceed the hard input budget, compact them oldest-first as a safety net.
    if after > INPUT_TOKEN_BUDGET:
        for _, block in recent_locations:
            if after <= COMPACTION_TARGET_TOKENS:
                break
            compacted_paths.append(store_tool_result(block))
            after = estimate_request_tokens(messages, system_prompt)

    if compacted_paths:
        print(
            "\033[35m[context] "
            f"{before} -> {after} estimated input tokens; stored "
            f"{len(compacted_paths)} tool result(s) under "
            f"{TOOL_RESULT_DIR.relative_to(WORKDIR).as_posix()}\033[0m"
        )
    elif after > INPUT_TOKEN_BUDGET:
        print(
            "\033[31m[context] Estimated input exceeds the configured budget, "
            "but no inline tool results remain to compact.\033[0m"
        )
    return len(compacted_paths)

# -- Agent loop --

def agent_loop(messages: list):
    while True:
        for warning in MEMORY.prepare():
            print(f"\033[35m[memory] {warning}\033[0m")
        system_prompt = build_system_prompt()
        compact_context_if_needed(messages, system_prompt)
        response = client.messages.create(
            model=MODEL, system=system_prompt, messages=messages,
            tools=TOOLS, max_tokens=MAX_OUTPUT_TOKENS,
        )

        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        if not tool_calls:
            return

        results = []
        for block in tool_calls:
            print(f"\033[33m> {block.name}\033[0m")

            # s03 change: run through permission pipeline before executing
            if not check_permission(block, WORKDIR):
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": "Permission denied."})
                continue

            handler = TOOL_HANDLERS.get(block.name)
            try:
                output = handler(**block.input) if handler else f"Unknown: {block.name}"
            except Exception as error:
                # A tool call with wrong or missing arguments must not end the
                # session: report it to the model so it can retry.
                output = f"Error: {type(error).__name__}: {error}"
            print(str(output)[:200])
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    if MEMORY.enabled:
        print(f"Project memory enabled at {MEMORY.memory_dir}")
    else:
        print(f"Project memory disabled: {MEMORY.disabled_reason}")
    print("Enter a question, press Enter to send. Type q to quit.\n")

    history = []
    while True:
        try:
            # \001/\002 tell Readline the ANSI escapes have zero display width.
            query = input("\001\033[36m\002user >> \001\033[0m\002")
        except (EOFError, KeyboardInterrupt):
            break
        if not query.strip():
            continue
        if query.strip().lower() in ("q", "exit"):
            break
        history.append({"role": "user", "content": query})
        agent_loop(history)
        for block in history[-1]["content"]:
            if getattr(block, "type", None) == "text":
                print(block.text)
        print()
