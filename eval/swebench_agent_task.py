#!/usr/bin/env python3
"""Run one SWE-bench repository task through the Scale Code harness."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import time
from pathlib import Path


class TurnLimit(Exception):
    pass


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, errors="replace", check=False
    )


def model_patch() -> str:
    """Return tracked edits plus intent-to-add untracked source files."""
    status = git("status", "--porcelain=v1", "-z").stdout
    entries = [entry for entry in status.split("\0") if entry]
    for entry in entries:
        if not entry.startswith("?? "):
            continue
        path = entry[3:]
        if path == "mem" or path.startswith(("mem/", ".scale-code/")):
            continue
        git("add", "-N", "--", path)
    return git(
        "diff",
        "--binary",
        "--",
        ".",
        ":(exclude)mem/**",
        ":(exclude).scale-code/**",
    ).stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-code-repo", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="model")
    parser.add_argument("--instance", required=True)
    parser.add_argument("--problem-file", required=True)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    problem = Path(args.problem_file).read_text(encoding="utf-8")
    prompt = (
        "Fix the repository issue below. Work directly in the current repository: "
        "inspect the relevant code, implement the smallest correct fix, and run focused "
        "tests. Do not use the internet. Do not edit generated project-memory files "
        "directly. When finished, give a concise summary and the tests you ran.\n\n"
        f"Issue:\n{problem}"
    )

    sys.path.insert(0, args.scale_code_repo)
    log = io.StringIO()
    result: dict[str, object] = {
        "instance_id": args.instance,
        "status": "ok",
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    started = time.perf_counter()
    try:
        with contextlib.redirect_stdout(log):
            from anthropic import Anthropic
            from harness import agent_loop as loop
            from harness import agent_tools

            client = Anthropic(base_url=args.base_url, api_key="local")
            real_create = client.messages.create

            def counted_create(**kwargs):
                if int(result["model_calls"]) >= args.max_turns:
                    raise TurnLimit()
                result["model_calls"] = int(result["model_calls"]) + 1
                response = real_create(**kwargs)
                usage = getattr(response, "usage", None)
                if usage is not None:
                    result["input_tokens"] = int(result["input_tokens"]) + int(
                        getattr(usage, "input_tokens", 0) or 0
                    )
                    result["output_tokens"] = int(result["output_tokens"]) + int(
                        getattr(usage, "output_tokens", 0) or 0
                    )
                return response

            client.messages.create = counted_create
            loop.client = client
            loop.MODEL = args.model
            loop.MEMORY.client = client
            loop.MEMORY.model = args.model
            agent_tools.ask_user = lambda tool_name, tool_args, reason: "deny"
            result["memory_enabled"] = bool(loop.MEMORY.enabled)

            messages = [{"role": "user", "content": prompt}]
            try:
                outcome = loop.agent_loop(
                    messages,
                    policy=loop.AgentRunPolicy(
                        require_workspace_change=True,
                        require_validation=True,
                        max_model_calls=args.max_turns,
                    ),
                )
                result["harness_outcome"] = loop.to_plain_data(outcome)
                if outcome.status != "complete":
                    result["status"] = outcome.status
            except TurnLimit:
                result["status"] = "turn_limit"
            result["transcript"] = loop.to_plain_data(messages)
    except Exception as error:
        result["status"] = "error"
        result["error"] = f"{type(error).__name__}: {error}"[:1000]

    result["seconds"] = time.perf_counter() - started
    result["model_patch"] = model_patch()
    result["agent_stdout"] = log.getvalue()[-50000:]
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
