#!/usr/bin/env python3
"""Replay one recorded request and report what the stream contains.

Used before a load sweep to confirm a serving configuration returns the same
kinds of output as the baseline: reasoning text, tool calls or visible text,
and a completion-token count in the final usage event.
"""
import argparse
import json
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8001/v1")
    p.add_argument("--requests", default="starter/requests.jsonl")
    p.add_argument("--index", type=int, default=0, help="Which recorded request to send")
    p.add_argument("--model", default="model")
    args = p.parse_args()

    with open(args.requests) as f:
        body = json.loads(f.readlines()[args.index])
    body.update(model=args.model, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    counts = {"reasoning": 0, "content": 0, "tool_calls": 0}
    usage, tool_names, finish = None, [], None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    counts["reasoning"] += 1
                if delta.get("content"):
                    counts["content"] += 1
                for call in delta.get("tool_calls") or []:
                    counts["tool_calls"] += 1
                    name = (call.get("function") or {}).get("name")
                    if name:
                        tool_names.append(name)
    print(json.dumps({"chunks": counts, "tool_names": tool_names, "finish_reason": finish, "usage": usage}))


if __name__ == "__main__":
    main()
