#!/usr/bin/env python3
"""Run one system version over a HumanEval+ split and score it with evalplus.

System versions ("arms"):
  agent  the scale-code agent loop with its tools (eval/agent_task.py)
  bare   one model call with no tools and no application layer
  ref    the dataset's reference solutions (scorer check; expect 100%)
  empty  functions that only `pass` (scorer check; expect 0%)

Everything here is meant to run inside the eval/Dockerfile image.
"""
import argparse
import concurrent.futures
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

DATA = Path(os.environ.get("HUMANEVAL_FULL_PATH", "/data/HumanEvalPlus.jsonl"))
BARE_MESSAGE = (
    "Complete the following Python function so that it does what its docstring says. "
    "Reply with the complete function in one ```python code block.\n\n{prompt}"
)


def load_problems():
    return {t["task_id"]: t for t in map(json.loads, DATA.read_text().splitlines())}


def make_split(problems, n_dev=24, seed=0):
    ids = sorted(problems, key=lambda t: int(t.split("/")[1]))
    random.Random(seed).shuffle(ids)
    return {"seed": seed, "dev": sorted(ids[:n_dev], key=lambda t: int(t.split("/")[1])),
            "test": sorted(ids[n_dev:], key=lambda t: int(t.split("/")[1]))}


def run_agent(task, args, workdir):
    folder = workdir / task["task_id"].replace("/", "_")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    (folder / "solution.py").write_text(task["prompt"] + "    pass\n")
    out = folder.parent / (folder.name + ".result.json")
    out.unlink(missing_ok=True)
    start = time.perf_counter()
    try:
        subprocess.run(
            [sys.executable, str(Path(args.repo) / "eval" / "agent_task.py"), "--repo", args.repo,
             "--base-url", args.url, "--entry-point", task["entry_point"],
             "--max-turns", str(args.max_turns), "--out", str(out)],
            cwd=folder, timeout=args.task_timeout, capture_output=True, text=True,
        )
        result = json.loads(out.read_text())
    except subprocess.TimeoutExpired:
        solution = folder / "solution.py"
        result = {"status": "timeout", "seconds": time.perf_counter() - start, "model_calls": None,
                  "solution": solution.read_text(errors="replace") if solution.is_file() else ""}
    except Exception as error:
        result = {"status": "error", "error": f"{type(error).__name__}: {error}"[:500],
                  "seconds": time.perf_counter() - start, "solution": ""}
    return result


def run_bare(task, args, workdir):
    from anthropic import Anthropic
    from evalplus.sanitize import sanitize

    client = Anthropic(base_url=args.url, api_key="local")
    result = {"status": "ok", "model_calls": 1}
    start = time.perf_counter()
    try:
        response = client.messages.create(
            model="model", max_tokens=8000,
            messages=[{"role": "user", "content": BARE_MESSAGE.format(prompt=task["prompt"])}],
        )
        text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
        result.update(input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens,
                      raw_text=text, solution=sanitize(text, task["entry_point"]))
    except Exception as error:
        result.update(status="error", error=f"{type(error).__name__}: {error}"[:500], solution="")
    result["seconds"] = time.perf_counter() - start
    return result


def percentile(values, q):
    s = sorted(values)
    return s[max(0, math.ceil(q / 100.0 * len(s)) - 1)] if s else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["agent", "bare", "ref", "empty"])
    p.add_argument("--url", help="Anthropic-style base URL of the model server")
    p.add_argument("--split-file", default="/repo/eval/split.json")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--limit", type=int, default=0, help="Only the first N tasks of the split (smoke tests)")
    p.add_argument("--out", help="Output folder for this run")
    p.add_argument("--repo", default="/repo")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=15)
    p.add_argument("--task-timeout", type=float, default=900.0)
    p.add_argument("--min-time-limit", type=float, default=10.0, help="evalplus minimum time limit per test (s)")
    p.add_argument("--gt-time-limit-factor", type=float, default=20.0,
                   help="evalplus time limit as a multiple of the reference solution's time")
    p.add_argument("--write-split", help="Write the fixed dev/test split to this path and exit")
    args = p.parse_args()

    problems = load_problems()
    if args.write_split:
        split = make_split(problems)
        Path(args.write_split).write_text(json.dumps(split, indent=1) + "\n")
        print(f"dev {len(split['dev'])}, test {len(split['test'])}")
        return

    split = json.loads(Path(args.split_file).read_text())
    ids = split[args.split][: args.limit or None]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    workdir = out / "work"
    transcripts = out / "transcripts"
    transcripts.mkdir(exist_ok=True)

    def run(task_id):
        task = problems[task_id]
        if args.arm == "agent":
            return task_id, run_agent(task, args, workdir)
        if args.arm == "bare":
            return task_id, run_bare(task, args, workdir)
        body = task["canonical_solution"] if args.arm == "ref" else "    pass\n"
        return task_id, {"status": "ok", "seconds": 0.0, "model_calls": 0, "solution": task["prompt"] + body}

    wall_start = time.perf_counter()
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for task_id, result in pool.map(run, ids):
            results[task_id] = result
            print(f"{task_id}: {result['status']} {result.get('seconds', 0):.1f}s calls={result.get('model_calls')}", flush=True)
    wall = time.perf_counter() - wall_start

    with open(out / "samples.jsonl", "w") as f:
        for task_id in ids:
            f.write(json.dumps({"task_id": task_id, "solution": results[task_id]["solution"]}) + "\n")
    for task_id in ids:
        name = task_id.replace("/", "_")
        (transcripts / f"{name}.json").write_text(json.dumps(results[task_id], indent=1, default=str))

    # Score with the official evaluator on exactly this subset of problems.
    subset = out / "problems_subset.jsonl"
    subset.write_text("".join(json.dumps(problems[t]) + "\n" for t in ids))
    for old in glob.glob(str(out / "*eval_results.json")):
        os.remove(old)
    env = dict(os.environ, HUMANEVAL_OVERRIDE_PATH=str(subset))
    env.setdefault("EVALPLUS_MAX_MEMORY_BYTES", "-1")  # the container already has a memory limit
    score = subprocess.run(
        [sys.executable, "-m", "evalplus.evaluate", "--dataset", "humaneval",
         "--samples", str(out / "samples.jsonl"), "--i-just-wanna-run",
         # Generous time limits: with the defaults, two reference solutions time
         # out on the largest extra tests when the machine is busy.
         "--min-time-limit", str(args.min_time_limit),
         "--gt-time-limit-factor", str(args.gt_time_limit_factor)],
        env=env, capture_output=True, text=True, cwd=out,
    )
    (out / "evalplus_stdout.txt").write_text(score.stdout + "\n--- stderr ---\n" + score.stderr)
    files = glob.glob(str(out / "*eval_results.json"))
    if not files:
        print(score.stdout[-2000:], score.stderr[-2000:])
        raise SystemExit("evalplus produced no result file")
    evaluated = json.load(open(files[0]))["eval"]

    rows = []
    for task_id in ids:
        outcome = evaluated[task_id][0]
        r = results[task_id]
        rows.append({
            "task_id": task_id, "status": r["status"],
            "base_pass": outcome["base_status"] == "pass", "plus_pass": outcome["plus_status"] == "pass",
            "seconds": r.get("seconds"), "model_calls": r.get("model_calls"),
            "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"),
            "error": r.get("error"),
        })
    with open(out / "per_task.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    n = len(rows)
    plus = sum(r["plus_pass"] for r in rows) / n
    base = sum(r["base_pass"] for r in rows) / n
    seconds = [r["seconds"] for r in rows if r["seconds"] is not None]
    calls = [r["model_calls"] for r in rows if r["model_calls"]]
    summary = {
        "arm": args.arm, "url": args.url, "split": args.split, "n": n,
        "concurrency": args.concurrency, "max_turns": args.max_turns,
        "plus_pass_rate": plus, "plus_se": math.sqrt(plus * (1 - plus) / n),
        "base_pass_rate": base, "base_se": math.sqrt(base * (1 - base) / n),
        "status_counts": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
        "latency_p50_s": percentile(seconds, 50), "latency_p95_s": percentile(seconds, 95),
        "mean_model_calls": sum(calls) / len(calls) if calls else 0,
        "mean_output_tokens": (sum(r["output_tokens"] or 0 for r in rows) / n),
        "wall_seconds": wall,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
