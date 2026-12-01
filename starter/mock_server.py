#!/usr/bin/env python3
"""Tiny fake OpenAI-compatible server for trying the starter scripts without a GPU.

It streams made-up tokens and slows down as more requests are active, so the
load sweep produces curves with a realistic shape. The numbers mean nothing.
Run it on Linux or macOS: on Windows, delays under about 16 ms are skipped.

Example:
    python mock_server.py --port 8000 --tpot-ms 20 --slots 16

Requires: aiohttp
"""
import argparse
import asyncio
import json

from aiohttp import web

active = 0


async def chat(request):
    global active
    cfg = request.app["cfg"]
    body = await request.json()
    n_out = min(int(body.get("max_tokens") or 64), 256)
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    active += 1
    try:
        # "Prefill": waits longer when the server is busy.
        await asyncio.sleep(cfg.prefill_ms / 1000 * max(1.0, active / cfg.slots))
        for i in range(n_out):
            # "Decode": each step slows down once more requests are active than there are slots.
            await asyncio.sleep(cfg.tpot_ms / 1000 * max(1.0, active / cfg.slots))
            chunk = {"choices": [{"index": 0, "delta": {"content": f"tok{i} "}}]}
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        usage = {"choices": [], "usage": {"completion_tokens": n_out}}
        await resp.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
    finally:
        active -= 1
    return resp


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--tpot-ms", type=float, default=20.0, help="Per-token delay when idle")
    p.add_argument("--prefill-ms", type=float, default=80.0, help="Time to first token when idle")
    p.add_argument("--slots", type=int, default=16, help="Concurrency at which the server starts to slow down")
    cfg = p.parse_args()
    app = web.Application()
    app["cfg"] = cfg
    app.router.add_post("/v1/chat/completions", chat)
    web.run_app(app, port=cfg.port, print=None)


if __name__ == "__main__":
    main()
