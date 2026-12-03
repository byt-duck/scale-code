#!/usr/bin/env python3
import json
import math
import os
import re
import uuid
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from types import SimpleNamespace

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
    from .agent_context import ContextBuilder, append_memory_events
    from .agent_memory import MemoryManager
    from .agent_tools import TOOLS, build_tool_handlers, check_permission
else:
    from agent_context import ContextBuilder, append_memory_events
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
CONTEXT = ContextBuilder(
    workdir=WORKDIR,
    project_root=PROJECT_ROOT,
    tools=TOOLS,
    memory=MEMORY,
)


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
SESSION_STARTED = False


# -- Run policy and completion state --

@dataclass(frozen=True)
class AgentRunPolicy:
    """Postconditions for one user task.

    Interactive callers can leave ``require_workspace_change`` unset and let
    the harness infer it from the request. Evaluators and other automated
    callers should state the contract explicitly.
    """

    require_workspace_change: bool | None = None
    required_paths: tuple[str, ...] = ()
    require_validation: bool = True
    max_model_calls: int = int(os.environ.get("AGENT_MAX_MODEL_CALLS", "20"))
    max_recovery_attempts: int = int(os.environ.get(
        "AGENT_MAX_RECOVERY_ATTEMPTS", "2"
    ))
    max_post_validation_tool_calls: int = int(os.environ.get(
        "AGENT_MAX_POST_VALIDATION_TOOL_CALLS", "2"
    ))


@dataclass
class AgentRunOutcome:
    status: str
    model_calls: int
    successful_mutations: int
    validation_after_mutation: bool
    changed_paths: list[str] = field(default_factory=list)
    message: str = ""


CHANGE_ACTION_RE = re.compile(
    r"\b(?:add|build|change|complete|create|edit|fix|implement|modify|move|"
    r"refactor|remove|rename|replace|update|write)\b",
    re.IGNORECASE,
)
CHANGE_OBJECT_RE = re.compile(
    r"\b(?:bug|code|file|function|implementation|issue|method|module|project|"
    r"repo(?:sitory)?|script|test)s?\b|[\w./-]+\.[A-Za-z0-9]{1,8}\b",
    re.IGNORECASE,
)
QUESTION_ONLY_RE = re.compile(
    r"^\s*(?:can you explain|could you explain|describe|diagnose|how |review |"
    r"tell me|what |why )",
    re.IGNORECASE,
)
MUTATING_TOOLS = {"write_file", "edit_file"}
VALIDATION_TOOLS = {"bash"}
VALIDATION_COMMAND_RE = re.compile(
    r"(?:^|[;&|\s])(?:python\d*|pytest|tox|nox|ruff|mypy|pyright|"
    r"cargo\s+test|go\s+test|npm\s+(?:run\s+)?test|pnpm\s+(?:run\s+)?test|"
    r"yarn\s+test|make\s+(?:\w*test\w*)|mvn\s+test|gradle\w*\s+\w*test\w*)\b",
    re.IGNORECASE,
)
RECOVERY_MAX_OUTPUT_TOKENS = int(os.environ.get(
    "AGENT_RECOVERY_MAX_OUTPUT_TOKENS", "2048"
))


def _message_text(message: dict) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    pieces = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            pieces.append(str(block.get("text", "")))
    return "\n".join(pieces)


def infer_workspace_change_request(messages: list) -> bool:
    """Conservatively detect requests whose success requires editing files."""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _message_text(message).strip()
        if not text or text.startswith("<project-memory-event>"):
            continue
        if QUESTION_ONLY_RE.search(text) and not re.search(
            r"\b(?:and|then)\s+(?:fix|implement|change|update|edit)\b",
            text,
            re.IGNORECASE,
        ):
            return False
        return bool(CHANGE_ACTION_RE.search(text) and CHANGE_OBJECT_RE.search(text))
    return False


def _successful_tool_output(output) -> bool:
    text = str(output)
    return not (
        text.startswith("Error:")
        or text.startswith("Permission denied")
        or text.startswith("Unknown:")
    )


def _workspace_relative_path(path: str) -> str:
    """Normalize absolute or relative tool paths to one workspace-relative key."""
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (WORKDIR / candidate).resolve()
    try:
        return resolved.relative_to(WORKDIR.resolve()).as_posix()
    except ValueError:
        return candidate.as_posix()


def _is_validation_command(command: str) -> bool:
    """Recognize commands that execute code or a focused validation tool."""
    return bool(VALIDATION_COMMAND_RE.search(command))


def _tool_error(name: str) -> str:
    available = ", ".join(tool["name"] for tool in TOOLS)
    if name == "str_replace_editor":
        return (
            "Error: `str_replace_editor` is unavailable. Use read_file to view, "
            "edit_file with path/old_text/new_text to replace text, or write_file "
            "with path/content to create or overwrite a file. Call one of those "
            "tools now."
        )
    return f"Error: unknown tool `{name}`. Available tools: {available}."


def _normalize_tool_call(block):
    """Translate common model-native editor calls into harness-native tools.

    Nemotron was post-trained on traces that sometimes use Claude's legacy
    ``str_replace_editor`` name. It is intentionally not advertised, but a
    small compatibility adapter is safer than wasting a model turn or failing
    an otherwise valid edit.
    """
    if block.name != "str_replace_editor":
        return block, None
    arguments = dict(block.input or {})
    command = str(arguments.get("command", ""))
    path = arguments.get("path")
    if command == "view" and path:
        translated = {"path": path}
        view_range = arguments.get("view_range")
        if isinstance(view_range, list) and len(view_range) == 2:
            start, end = view_range
            if isinstance(start, int) and isinstance(end, int) and start > 0:
                translated["offset"] = start - 1
                if end >= start:
                    translated["limit"] = end - start + 1
        return SimpleNamespace(
            id=block.id, name="read_file", input=translated
        ), "str_replace_editor(view) -> read_file"
    if command == "str_replace" and path:
        old_text = arguments.get("old_str", arguments.get("old_text"))
        new_text = arguments.get("new_str", arguments.get("new_text"))
        if old_text is not None and new_text is not None:
            return SimpleNamespace(
                id=block.id,
                name="edit_file",
                input={"path": path, "old_text": old_text, "new_text": new_text},
            ), "str_replace_editor(str_replace) -> edit_file"
    if command == "create" and path:
        content = arguments.get("file_text", arguments.get("content"))
        if content is not None:
            return SimpleNamespace(
                id=block.id,
                name="write_file",
                input={"path": path, "content": content},
            ), "str_replace_editor(create) -> write_file"
    return block, None


def _control_message(reason: str) -> dict:
    return {
        "role": "user",
        "content": (
            "<agent-control>\n"
            f"{reason}\n"
            "Do not repeat your analysis or merely describe code. Take the next "
            "concrete action with one of the available tools.\n"
            "</agent-control>"
        ),
    }


def _finalization_message() -> dict:
    return {
        "role": "user",
        "content": (
            "<agent-control>\n"
            "The requested file change is complete and post-change validation "
            "succeeded. Do not call another tool. Reply now with only a concise "
            "summary of the change and validation.\n"
            "</agent-control>"
        ),
    }


# -- Context compaction --

def to_plain_data(value):
    """Convert SDK response objects into JSON-serializable request data."""
    if is_dataclass(value) and not isinstance(value, type):
        return to_plain_data(asdict(value))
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

def agent_loop(
    messages: list,
    policy: AgentRunPolicy | None = None,
) -> AgentRunOutcome:
    """Run the model until it satisfies the task's completion contract.

    A response without tool calls is only a *proposed* completion. For coding
    changes, the harness verifies that the model actually changed a file and
    ran a command after its final mutation. This prevents a long reasoning-only
    response, a truncated response, or a prose-only answer from silently being
    treated as successful work.
    """
    global SESSION_STARTED
    policy = policy or AgentRunPolicy()
    require_change = (
        infer_workspace_change_request(messages)
        if policy.require_workspace_change is None
        else policy.require_workspace_change
    )
    model_calls = 0
    recovery_attempts = 0
    recovery_mode = False
    successful_mutations = 0
    validation_after_mutation = False
    post_validation_tool_calls = 0
    force_finalize = False
    changed_paths: set[str] = set()
    required_paths = {Path(path).as_posix() for path in policy.required_paths}

    def postconditions_met() -> bool:
        return bool(
            require_change
            and successful_mutations > 0
            and not (required_paths - changed_paths)
            and (validation_after_mutation or not policy.require_validation)
        )

    def outcome(status: str, message: str = "") -> AgentRunOutcome:
        return AgentRunOutcome(
            status=status,
            model_calls=model_calls,
            successful_mutations=successful_mutations,
            validation_after_mutation=validation_after_mutation,
            changed_paths=sorted(changed_paths),
            message=message,
        )

    while True:
        if model_calls >= policy.max_model_calls:
            if postconditions_met():
                return outcome(
                    "complete",
                    "The change and validation completed before the model-call limit.",
                )
            return outcome(
                "turn_limit",
                f"Stopped after {model_calls} model calls before completion.",
            )
        if SESSION_STARTED:
            warnings, memory_events = MEMORY.reconcile_session()
            append_memory_events(messages, memory_events)
        else:
            warnings = MEMORY.start_session()
            SESSION_STARTED = True
        for warning in warnings:
            print(f"\033[35m[memory] {warning}\033[0m")
        system_prompt = CONTEXT.build()
        compact_context_if_needed(messages, system_prompt)
        request = {
            "model": MODEL,
            "system": system_prompt,
            "messages": messages,
            "max_tokens": (
                512 if force_finalize else
                min(MAX_OUTPUT_TOKENS, RECOVERY_MAX_OUTPUT_TOKENS)
                if recovery_mode else MAX_OUTPUT_TOKENS
            ),
        }
        if not force_finalize:
            request["tools"] = TOOLS
        response = client.messages.create(**request)
        model_calls += 1

        messages.append({"role": "assistant", "content": response.content})

        # Finalization is deliberately tool-free. The workspace postconditions
        # already passed; this call exists only to produce a user-facing summary.
        if force_finalize:
            return outcome("complete")

        tool_calls = [
            block for block in response.content if block.type == "tool_use"
        ]
        if not tool_calls:
            missing_required_paths = required_paths - changed_paths
            missing_change = require_change and (
                successful_mutations == 0 or bool(missing_required_paths)
            )
            missing_validation = (
                require_change
                and successful_mutations > 0
                and policy.require_validation
                and not validation_after_mutation
            )
            stop_reason = getattr(response, "stop_reason", None)

            if not missing_change and not missing_validation:
                return outcome("complete")

            if recovery_attempts >= policy.max_recovery_attempts:
                if missing_change:
                    return outcome(
                        "incomplete_no_change",
                        "The model stopped without successfully changing a file.",
                    )
                return outcome(
                    "incomplete_validation",
                    "The model changed files but did not validate the final change.",
                )

            recovery_attempts += 1
            recovery_mode = True
            if missing_change:
                reason = (
                    "Your previous response reached its output limit before taking "
                    "action. " if stop_reason == "max_tokens" else ""
                )
                required = (
                    " The required deliverable must still modify: "
                    + ", ".join(sorted(missing_required_paths))
                    + "."
                    if missing_required_paths else ""
                )
                messages.append(_control_message(
                    reason
                    + "This is a code-change task, but no file has been successfully "
                    "changed yet. Use edit_file or write_file now."
                    + required
                ))
            else:
                messages.append(_control_message(
                    "A file was changed, but no successful validation command was "
                    "run after the final change. Use bash now to run the smallest "
                    "relevant test, syntax check, or compile check."
                ))
            continue

        # Once the model acts, restore the normal response allowance. Recovery
        # attempts remain bounded across the task so a model cannot alternate
        # between prose-only responses and one-off actions forever.
        recovery_mode = False

        results = []
        traced_memory_ids: set[str] = set()
        direct_memory_events: list[dict[str, str]] = []
        for block in tool_calls:
            execution_block, compatibility_note = _normalize_tool_call(block)
            if compatibility_note:
                print(f"\033[33m> {compatibility_note}\033[0m")
            else:
                print(f"\033[33m> {block.name}\033[0m")

            # s03 change: run through permission pipeline before executing
            if not check_permission(execution_block, WORKDIR):
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": "Permission denied."})
                continue

            handler = TOOL_HANDLERS.get(execution_block.name)
            try:
                output = (
                    handler(**execution_block.input)
                    if handler else _tool_error(block.name)
                )
            except Exception as error:
                # A tool call with wrong or missing arguments must not end the
                # session: report it to the model so it can retry.
                schema = next(
                    (tool.get("input_schema", {}) for tool in TOOLS
                     if tool.get("name") == execution_block.name),
                    {},
                )
                output = (
                    f"Error: invalid arguments for `{execution_block.name}`: "
                    f"{type(error).__name__}: {error}. Expected schema: "
                    f"{json.dumps(schema, separators=(',', ':'))}"
                )
            print(str(output)[:200])
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

            if _successful_tool_output(output):
                if execution_block.name in MUTATING_TOOLS:
                    successful_mutations += 1
                    validation_after_mutation = False
                    post_validation_tool_calls = 0
                    path = str(execution_block.input.get("path", "")).strip()
                    if path:
                        changed_paths.add(_workspace_relative_path(path))
                elif (
                    execution_block.name in VALIDATION_TOOLS
                    and successful_mutations
                    and _is_validation_command(
                        str(execution_block.input.get("command", ""))
                    )
                ):
                    if validation_after_mutation:
                        post_validation_tool_calls += 1
                    else:
                        validation_after_mutation = True
                        post_validation_tool_calls = 0
                elif validation_after_mutation:
                    post_validation_tool_calls += 1

                if execution_block.name == "store_memory":
                    match = re.search(r"\bStored (mem-[A-Za-z0-9_-]+)\b", str(output))
                    if match:
                        traced_memory_ids.add(match.group(1))
                elif execution_block.name in {"update_memory", "delete_memory"}:
                    memory_id = str(execution_block.input.get("memory_id", ""))
                    if memory_id:
                        traced_memory_ids.add(memory_id)
                    if execution_block.name == "delete_memory":
                        direct_memory_events.append({
                            "type": "deleted",
                            "id": memory_id,
                            "reason": str(execution_block.input.get("reason", "")),
                        })

        messages.append({"role": "user", "content": results})
        append_memory_events(messages, direct_memory_events)
        MEMORY.acknowledge_traced_changes(traced_memory_ids)
        if (
            postconditions_met()
            and post_validation_tool_calls >= policy.max_post_validation_tool_calls
        ):
            messages.append(_finalization_message())
            force_finalize = True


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
        run_outcome = agent_loop(history)
        if history[-1].get("role") == "assistant":
            content = history[-1].get("content", [])
            for block in content if isinstance(content, list) else []:
                if getattr(block, "type", None) == "text":
                    print(block.text)
        if run_outcome.status != "complete":
            print(
                f"\033[31m[harness] {run_outcome.status}: "
                f"{run_outcome.message}\033[0m"
            )
        print()
