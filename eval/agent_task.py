#!/usr/bin/env python3
"""Run one HumanEval+ task through the unmodified scale-code agent loop.

Run with the task folder as the current directory: harness/agent_loop.py uses
the current directory as the agent workspace. The folder must already contain
solution.py with the function signature and docstring. The hidden tests are
never placed in the folder.

Three things are adjusted from outside, without editing the app:
  * the client points at the server under test,
  * permission prompts are answered "deny" so nothing waits for a keypress,
  * model calls are counted and capped at --max-turns.
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

TASK_MESSAGE = (
    "Complete the function `{entry_point}` in solution.py so that it does what its "
    "docstring says. You may run code with the bash tool to check your work. Do not "
    "change the function name or signature, and keep the solution in solution.py. "
    "When you are done, reply with a one-sentence summary."
)


class TurnLimit(Exception):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="/repo")
    p.add_argument("--base-url", required=True, help="Anthropic-style base URL of the model server")
    p.add_argument("--model", default="model")
    p.add_argument("--entry-point", required=True)
    p.add_argument("--max-turns", type=int, default=15)
    p.add_argument("--out", required=True, help="Where to write the result JSON")
    args = p.parse_args()

    sys.path.insert(0, args.repo)
    log = io.StringIO()
    result = {"status": "ok", "model_calls": 0, "input_tokens": 0, "output_tokens": 0}
    start = time.perf_counter()
    try:
        with contextlib.redirect_stdout(log):
            from anthropic import Anthropic
            from harness import agent_loop as loop
            from harness import agent_tools

            client = Anthropic(base_url=args.base_url, api_key="local")
            real_create = client.messages.create

            def counted_create(**kwargs):
                if result["model_calls"] >= args.max_turns:
                    raise TurnLimit()
                result["model_calls"] += 1
                response = real_create(**kwargs)
                usage = getattr(response, "usage", None)
                if usage is not None:
                    result["input_tokens"] += getattr(usage, "input_tokens", 0) or 0
                    result["output_tokens"] += getattr(usage, "output_tokens", 0) or 0
                return response

            client.messages.create = counted_create
            loop.client = client
            loop.MODEL = args.model
            agent_tools.ask_user = lambda tool_name, tool_args, reason: "deny"
            result["memory_enabled"] = bool(loop.MEMORY.enabled)

            messages = [{"role": "user", "content": TASK_MESSAGE.format(entry_point=args.entry_point)}]
            start = time.perf_counter()
            try:
                outcome = loop.agent_loop(
                    messages,
                    policy=loop.AgentRunPolicy(
                        require_workspace_change=True,
                        required_paths=("solution.py",),
                        require_validation=True,
                        max_model_calls=args.max_turns,
                    ),
                )
                result["harness_outcome"] = loop.to_plain_data(outcome)
                if outcome.status != "complete":
                    result["status"] = outcome.status
            except TurnLimit:
                result["status"] = "turn_limit"
            result["seconds"] = time.perf_counter() - start
            try:
                result["transcript"] = loop.to_plain_data(messages)
            except Exception:
                result["transcript"] = repr(messages)
    except Exception as error:  # server errors, context overflow, bad tool arguments, ...
        result["status"] = "error"
        result["error"] = f"{type(error).__name__}: {error}"[:500]
        result.setdefault("seconds", time.perf_counter() - start)

    solution = Path("solution.py")
    result["solution"] = solution.read_text(errors="replace") if solution.is_file() else ""
    result["agent_stdout"] = log.getvalue()[-20000:]
    Path(args.out).write_text(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
