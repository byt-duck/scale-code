#!/usr/bin/env python3
"""Open-loop load generator for OpenAI-compatible chat endpoints.

Replays recorded request bodies against /chat/completions at a fixed offered
rate and writes one CSV row per request. Requests are sent on a schedule that
is fixed before the run starts, so a slow server does not slow the client down
(open loop).

Each run sends requests for --duration seconds (and at least --num-requests
requests) after a warm-up, so every load level is measured in steady state.
Each replayed request gets a unique tag at the start of its last message, so a
repeated request is not answered entirely from the server's prefix cache.

Example:
    python loadgen.py --url http://localhost:8000/v1 --requests requests.jsonl \
        --rate 2 --out results/A_rate2.csv

Requires: aiohttp
"""
import argparse
import asyncio
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import aiohttp

FIELDS = [
    "idx", "warmup", "rate_rps", "scheduled_s", "sent_s", "ttft_s",
    "latency_s", "output_tokens", "tpot_s", "status", "error",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True,
                   help="Base URL of the server, e.g. http://localhost:8000/v1. For several replicas, "
                        "give their URLs separated by commas; requests rotate between them.")
    p.add_argument("--requests", required=True, help="JSONL file, one chat-completions request body per line")
    p.add_argument("--rate", type=float, required=True, help="Offered load in requests per second")
    p.add_argument("--out", required=True, help="Output CSV path")
    p.add_argument("--duration", type=float, default=120.0,
                   help="Seconds of measured sending after warm-up (default 120)")
    p.add_argument("--num-requests", type=int, default=200,
                   help="Minimum measured requests; the run is extended at low rates to reach it (default 200)")
    p.add_argument("--warmup-seconds", type=float, default=15.0,
                   help="Seconds of warm-up sending, excluded from results (default 15)")
    p.add_argument("--warmup", type=int, default=20, help="Minimum warm-up requests (default 20)")
    p.add_argument("--no-unique-tag", action="store_true",
                   help="Send recorded requests unchanged. Repeats may then be answered from the prefix cache.")
    p.add_argument("--arrival", choices=["poisson", "uniform"], default="poisson", help="Arrival process (default poisson)")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request timeout in seconds (default 300)")
    p.add_argument("--model", default=None, help="Override the model name in every request body")
    p.add_argument("--api-key", default=None, help="Bearer token, if the server needs one")
    p.add_argument("--seed", type=int, default=0, help="Seed for arrivals and request order (default 0)")
    return p.parse_args()


def load_bodies(path):
    bodies = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                bodies.append(json.loads(line))
    if not bodies:
        raise SystemExit(f"No requests found in {path}")
    return bodies


def arrival_times(n, rate, kind, rng):
    """Send times in seconds from the start of the run, fixed in advance."""
    times, t = [], 0.0
    for _ in range(n):
        times.append(t)
        t += rng.expovariate(rate) if kind == "poisson" else 1.0 / rate
    return times


def tag_last_message(body, tag):
    """Put a unique tag at the start of the last text message.

    Everything before that message (system prompt, earlier turns) is unchanged, so
    prefixes your application really shares are still reused. Only the exact
    repeat of a whole request stops being a cache hit.
    """
    messages = [dict(m) for m in body.get("messages") or []]
    for m in reversed(messages):
        content = m.get("content")
        if isinstance(content, str):
            m["content"] = f"[{tag}]\n{content}"
            break
        if isinstance(content, list):
            parts = [dict(part) if isinstance(part, dict) else part for part in content]
            text = next((part for part in parts if isinstance(part, dict) and part.get("type") == "text"), None)
            if text is not None:
                text["text"] = f"[{tag}]\n{text.get('text', '')}"
                m["content"] = parts
                break
    body["messages"] = messages


def percentile(values, q):
    """Nearest-rank percentile; works with float('inf') entries."""
    if not values:
        return float("nan")
    s = sorted(values)
    return s[max(0, math.ceil(q / 100.0 * len(s)) - 1)]


async def one_request(session, url, body, timeout, t0, rec):
    start = time.perf_counter()
    rec["sent_s"] = start - t0
    first = last = None
    chunks = 0
    usage_tokens = None
    try:
        async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            if resp.status != 200:
                text = (await resp.text())[:200].replace("\n", " ")
                rec.update(status="error", error=f"HTTP {resp.status}: {text}")
                return
            async for raw in resp.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if event.get("usage"):
                    usage_tokens = event["usage"].get("completion_tokens")
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    # Count visible text, reasoning text, and tool-call fragments as output.
                    if (delta.get("content") or delta.get("reasoning_content")
                            or delta.get("reasoning") or delta.get("tool_calls")):
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        last = now
                        chunks += 1
    except asyncio.TimeoutError:
        rec.update(status="timeout", error=f"no complete reply within {timeout:.0f}s")
        return
    except Exception as e:  # connection resets, malformed streams, etc.
        rec.update(status="error", error=f"{type(e).__name__}: {e}"[:200])
        return

    if first is None:
        rec.update(status="error", error="stream ended with no output")
        return
    n_out = usage_tokens if usage_tokens else chunks
    rec["ttft_s"] = first - start
    rec["latency_s"] = last - start
    rec["output_tokens"] = n_out
    if n_out > 1:
        rec["tpot_s"] = (last - first) / (n_out - 1)
    rec["status"] = "ok"


async def run(args):
    bodies = load_bodies(args.requests)
    rng = random.Random(args.seed)
    n_warmup = max(args.warmup, math.ceil(args.rate * args.warmup_seconds))
    n_measured = max(args.num_requests, math.ceil(args.rate * args.duration))
    total = n_warmup + n_measured
    times = arrival_times(total, args.rate, args.arrival, rng)
    order = list(range(len(bodies)))
    rng.shuffle(order)
    run_id = os.urandom(4).hex()  # differs between runs, so tags never repeat on a server that stays up
    print(f"sending {n_warmup} warm-up + {n_measured} measured requests over about {total / args.rate:.0f}s")

    urls = [u.strip().rstrip("/") + "/chat/completions" for u in args.url.split(",") if u.strip()]
    if not urls:
        raise SystemExit("--url is empty")
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    records, tasks = [], []

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), headers=headers) as session:
        t0 = time.perf_counter()
        for i, t in enumerate(times):
            delay = t - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            body = dict(bodies[order[i % len(order)]])
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
            if args.model:
                body["model"] = args.model
            if not args.no_unique_tag:
                tag_last_message(body, f"request {run_id}-{i}")
            rec = {k: "" for k in FIELDS}
            rec.update(idx=i, warmup=int(i < n_warmup), rate_rps=args.rate, scheduled_s=t)
            records.append(rec)
            url = urls[i % len(urls)]  # rotate between replicas
            tasks.append(asyncio.create_task(one_request(session, url, body, args.timeout, t0, rec)))
        await asyncio.gather(*tasks)
    return records


def summarize(records, rate):
    measured = [r for r in records if not r["warmup"]]
    ok = [r for r in measured if r["status"] == "ok"]
    failed = len(measured) - len(ok)
    # Failed and timed-out requests count as infinitely slow, so they are not silently dropped.
    ttfts = [r["ttft_s"] if r["status"] == "ok" else float("inf") for r in measured]
    tpots = [r["tpot_s"] for r in ok if r["tpot_s"] != ""]
    print(f"offered rate      {rate:g} req/s")
    print(f"measured requests {len(measured)}  (ok {len(ok)}, failed or timed out {failed})")
    if ok:
        window = max(r["sent_s"] + r["latency_s"] for r in ok) - min(r["sent_s"] for r in measured)
        tokens = sum(r["output_tokens"] for r in ok)
        print(f"TTFT  p50 {percentile(ttfts, 50):.3f}s   p95 {percentile(ttfts, 95):.3f}s")
        if tpots:
            p95 = percentile(tpots, 95)
            print(f"TPOT  p50 {percentile(tpots, 50) * 1000:.1f}ms  p95 {p95 * 1000:.1f}ms"
                  f"   (per-user speed at p95: {1 / p95:.1f} tok/s)")
        print(f"output throughput {tokens / window:.1f} tok/s over {window:.1f}s (all GPUs; divide by your GPU count)")
    lag = max((r["sent_s"] - r["scheduled_s"] for r in records if r["sent_s"] != ""), default=0.0)
    if lag > 0.1:
        print(f"WARNING: the client sent requests up to {lag:.2f}s behind schedule. "
              "The load generator machine may be overloaded; results at this rate are suspect.")


def main():
    args = parse_args()
    records = asyncio.run(run(args))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(records)
    summarize(records, args.rate)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
