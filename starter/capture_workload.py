#!/usr/bin/env python3
"""Run agent tasks and record every model call for starter/loadgen.py.

This script does not change the agent. It wraps the Anthropic client already
used by harness/baseline_agent_loop.py, records the arguments passed to
client.messages.create(), and converts them to OpenAI chat-completions JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

STARTER_DIR = Path(__file__).resolve().parent
REPO_ROOT = STARTER_DIR.parent
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT))

from harness import baseline_agent_loop as agent  # noqa: E402


def plain(value: Any) -> Any:
    """Turn Anthropic SDK objects into ordinary JSON-compatible values."""
    if hasattr(value, "model_dump"):
        return plain(value.model_dump())
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return "" if value is None else str(value)
    parts = []
    for block in value:
        block = plain(block)
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(part for part in parts if part)


def assistant_message(content: list[Any]) -> dict[str, Any]:
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for raw_block in content:
        block = plain(raw_block)
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            text_parts.append(str(block.get("text", "")))
        elif kind in {"thinking", "reasoning"}:
            reasoning_parts.append(
                str(block.get("thinking") or block.get("reasoning") or "")
            )
        elif kind == "tool_use":
            tool_calls.append(
                {
                    "id": str(block.get("id", "")),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name", "")),
                        "arguments": json.dumps(
                            block.get("input") or {}, separators=(",", ":")
                        ),
                    },
                }
            )
    result: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(text_parts) or None,
    }
    if reasoning_parts:
        result["reasoning_content"] = "\n".join(reasoning_parts)
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


def convert_message(message: dict[str, Any]) -> list[dict[str, Any]]:
    role = message.get("role")
    content = plain(message.get("content", ""))
    if role == "assistant" and isinstance(content, list):
        return [assistant_message(content)]
    if role != "user" or not isinstance(content, list):
        return [{"role": role, "content": text_content(content)}]

    converted: list[dict[str, Any]] = []
    pending_text: list[str] = []

    def flush_text() -> None:
        if pending_text:
            converted.append({"role": "user", "content": "\n".join(pending_text)})
            pending_text.clear()

    for block in content:
        if isinstance(block, str):
            pending_text.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            pending_text.append(str(block.get("text", "")))
        elif isinstance(block, dict) and block.get("type") == "tool_result":
            flush_text()
            result_text = text_content(block.get("content", ""))
            if block.get("is_error"):
                result_text = f"Error: {result_text}"
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id", "")),
                    "content": result_text,
                }
            )
    flush_text()
    return converted or [{"role": "user", "content": ""}]


def to_openai_request(arguments: dict[str, Any]) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    system = text_content(plain(arguments.get("system")))
    if system:
        messages.append({"role": "system", "content": system})
    for message in plain(arguments.get("messages") or []):
        messages.extend(convert_message(message))

    request: dict[str, Any] = {
        "model": arguments.get("model", "model"),
        "messages": messages,
        "max_tokens": int(arguments.get("max_tokens", 8000)),
        # Nemotron reasoning is enabled for both capture and replay.
        "chat_template_kwargs": {"enable_thinking": True},
    }
    for setting in ("temperature", "top_p", "top_k", "stop"):
        if arguments.get(setting) is not None:
            request[setting] = plain(arguments[setting])

    tools = []
    for tool in plain(arguments.get("tools") or []):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema")
                    or {"type": "object", "properties": {}},
                },
            }
        )
    if tools:
        request["tools"] = tools
        request["tool_choice"] = "auto"
    return request


def canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class Recorder:
    def __init__(self, requests_path: Path, manifest_path: Path):
        self.requests_path = requests_path
        self.manifest_path = manifest_path
        self.task_id = "unknown"
        self.call_index = 0
        self.hashes: set[str] = set()
        if requests_path.exists():
            for line in requests_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    body = json.loads(line)
                    self.hashes.add(self.digest(body))

    @staticmethod
    def digest(body: dict[str, Any]) -> str:
        return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()

    def record(self, arguments: dict[str, Any]) -> None:
        body = to_openai_request(arguments)
        digest = self.digest(body)
        self.call_index += 1
        if digest in self.hashes:
            return
        self.hashes.add(digest)
        with self.requests_path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(body) + "\n")
        with self.manifest_path.open("a", encoding="utf-8") as handle:
            handle.write(
                canonical_json(
                    {
                        "request_hash": digest,
                        "request_index": len(self.hashes) - 1,
                        "task_id": self.task_id,
                        "call_index": self.call_index,
                    }
                )
                + "\n"
            )


class RecordingMessages:
    def __init__(self, messages: Any, recorder: Recorder):
        self._messages = messages
        self._recorder = recorder

    def create(self, **arguments: Any) -> Any:
        response = self._messages.create(**arguments)
        self._recorder.record(arguments)
        return response


class RecordingClient:
    def __init__(self, client: Any, recorder: Recorder):
        self._client = client
        self.messages = RecordingMessages(client.messages, recorder)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def load_tasks(path: Path) -> list[dict[str, str]]:
    tasks = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        task = json.loads(line)
        if not task.get("id") or not task.get("prompt"):
            raise SystemExit(f"{path}:{number}: each task needs id and prompt")
        tasks.append(task)
    return tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=STARTER_DIR / "tasks.jsonl")
    parser.add_argument("--requests", type=Path, default=STARTER_DIR / "requests.jsonl")
    parser.add_argument(
        "--manifest", type=Path, default=STARTER_DIR / "requests_manifest.jsonl"
    )
    parser.add_argument("--min-requests", type=int, default=50)
    parser.add_argument("--min-tasks", type=int, default=10)
    parser.add_argument("--fresh", action="store_true", help="replace prior capture files")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.requests = args.requests.resolve()
    args.manifest = args.manifest.resolve()
    if args.fresh:
        args.requests.unlink(missing_ok=True)
        args.manifest.unlink(missing_ok=True)

    recorder = Recorder(args.requests, args.manifest)
    agent.client = RecordingClient(agent.client, recorder)
    tasks = load_tasks(args.tasks)
    tasks_run = 0

    for task in tasks:
        if len(recorder.hashes) >= args.min_requests and tasks_run >= args.min_tasks:
            break
        tasks_run += 1
        recorder.task_id = task["id"]
        recorder.call_index = 0
        print(f"\n[{task['id']}] {task['prompt']}")
        history = [{"role": "user", "content": task["prompt"]}]
        try:
            agent.agent_loop(history)
        except Exception as error:
            # A single long or malformed agent trajectory should not discard
            # the valid requests already captured from this and other tasks.
            print(f"task ended with {type(error).__name__}: {error}", file=sys.stderr)
            continue
        for block in history[-1].get("content", []):
            if getattr(block, "type", None) == "text":
                print(block.text)
        print(f"distinct requests: {len(recorder.hashes)}")

    if len(recorder.hashes) < args.min_requests or tasks_run < args.min_tasks:
        print(
            f"ERROR: captured {len(recorder.hashes)} distinct requests; "
            f"need at least {args.min_requests} requests from {args.min_tasks} tasks",
            file=sys.stderr,
        )
        return 1
    print(
        f"\nCaptured {len(recorder.hashes)} distinct requests from "
        f"{tasks_run} tasks in {args.requests}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
