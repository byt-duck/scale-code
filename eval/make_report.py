#!/usr/bin/env python3
"""Build eval/EVAL_RESULTS.md from the per-task files in eval/results/<run>/."""
import argparse
import json
import math
from pathlib import Path

RUNS = [
    ("test_bare_bf16", "Bare model, one call, no tools (BF16)"),
    ("test_agent_bf16_repaired", "Agent with completion gate (BF16)"),
    ("test_agent_bf16", "Agent with tools (BF16)"),
    ("test_agent_bf16_unfixed", "Agent with tools, before the tool-error fix (BF16)"),
    ("test_agent_fp8", "Agent with tools (FP8 weights)"),
]
PAIRS = [
    ("test_agent_bf16_repaired", "test_bare_bf16", "Repaired agent vs bare model (both BF16)"),
    ("test_agent_bf16_repaired", "test_agent_bf16", "Completion gate: repaired vs original agent (both BF16)"),
    ("test_agent_bf16", "test_bare_bf16", "Application layer: agent vs bare model (both BF16)"),
    ("test_agent_fp8", "test_agent_bf16", "Quantization: agent on FP8 vs agent on BF16"),
    ("test_agent_bf16", "test_agent_bf16_unfixed", "Tool-error fix: agent after vs before (both BF16)"),
]


def pct(values, q):
    s = sorted(values)
    return s[max(0, math.ceil(q / 100.0 * len(s)) - 1)] if s else float("nan")


def load(folder):
    rows = [json.loads(line) for line in (folder / "per_task.jsonl").read_text().splitlines()]
    return {r["task_id"]: r for r in rows}


def rate(rows, key):
    n = len(rows)
    p = sum(r[key] for r in rows.values()) / n
    return p, math.sqrt(p * (1 - p) / n), sum(r[key] for r in rows.values()), n


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(here / "results"))
    p.add_argument("--out", default=str(here / "EVAL_RESULTS.md"))
    args = p.parse_args()
    results = Path(args.results)
    data = {name: load(results / name) for name, _ in RUNS if (results / name / "per_task.jsonl").is_file()}
    split = json.loads((here / "split.json").read_text())

    out = ["# Task 2 quality evaluation: HumanEval+", "",
           f"Development set: {len(split['dev'])} tasks. Held-out test set: {len(split['test'])} tasks "
           f"(fixed split, seed {split['seed']}, in `eval/split.json`). All numbers below are on the test set.",
           "Metric: pass@1, the share of tasks whose one submitted solution passes every hidden unit test, "
           "scored with the official `evalplus` evaluator. One attempt per task, server-default sampling. "
           "The error column is one binomial standard error.", "",
           "## Pass rate", "",
           "| System | HumanEval+ pass@1 | HumanEval (base tests) pass@1 | Passed / tasks | Not finished normally |",
           "|---|---:|---:|---:|---|"]
    for name, label in RUNS:
        if name not in data:
            continue
        rows = data[name]
        plus, plus_se, k, n = rate(rows, "plus_pass")
        base, base_se, _, _ = rate(rows, "base_pass")
        bad = {}
        for r in rows.values():
            if r["status"] != "ok":
                bad[r["status"]] = bad.get(r["status"], 0) + 1
        bad_text = ", ".join(f"{v} {s}" for s, v in sorted(bad.items())) or "none"
        out.append(f"| {label} | {100 * plus:.1f}% ± {100 * plus_se:.1f} | {100 * base:.1f}% ± {100 * base_se:.1f} | {k} / {n} | {bad_text} |")

    out += ["", "## Cost and end-to-end latency per user action", "",
            "One user action is one task: from sending the request to the system's final answer. "
            "Measured over the test set at 4 tasks in parallel against one server.", "",
            "| System | p50 latency (s) | p95 latency (s) | Mean model calls | Mean output tokens |",
            "|---|---:|---:|---:|---:|"]
    for name, label in RUNS:
        if name not in data:
            continue
        rows = list(data[name].values())
        secs = [r["seconds"] for r in rows if r["seconds"] is not None]
        calls = [r["model_calls"] for r in rows if r["model_calls"]]
        toks = [r["output_tokens"] or 0 for r in rows]
        out.append(f"| {label} | {pct(secs, 50):.1f} | {pct(secs, 95):.1f} | {sum(calls) / max(1, len(calls)):.1f} | {sum(toks) / len(toks):.0f} |")

    out += ["", "## Paired comparisons (same tasks, HumanEval+ tests)", "",
            "| Comparison (first vs second) | Both pass | Only first passes | Only second passes | Neither | Difference in pass rate |",
            "|---|---:|---:|---:|---:|---:|"]
    for a, b, label in PAIRS:
        if a not in data or b not in data:
            continue
        ids = sorted(set(data[a]) & set(data[b]))
        both = sum(data[a][t]["plus_pass"] and data[b][t]["plus_pass"] for t in ids)
        only_a = sum(data[a][t]["plus_pass"] and not data[b][t]["plus_pass"] for t in ids)
        only_b = sum(data[b][t]["plus_pass"] and not data[a][t]["plus_pass"] for t in ids)
        neither = len(ids) - both - only_a - only_b
        out.append(f"| {label} | {both} | {only_a} | {only_b} | {neither} | {100 * (only_a - only_b) / len(ids):+.1f} points |")

    out += ["", "## Tasks failed, by system", ""]
    for name, label in RUNS:
        if name not in data:
            continue
        failed = [f"{t.split('/')[1]}" + ("" if r["status"] == "ok" else f" ({r['status']})")
                  for t, r in sorted(data[name].items(), key=lambda kv: int(kv[0].split("/")[1])) if not r["plus_pass"]]
        out.append(f"- **{label}:** {', '.join(failed) or 'none'}")
    out += ["", "## How the failed agent tasks ended", "",
            "A failed task is counted as \"file never edited\" when `solution.py` still ends with the "
            "`pass` placeholder it started with.", "",
            "| System | Failed | File never edited | Edited but wrong | Of the never-edited: stopped at the turn limit or on an error |",
            "|---|---:|---:|---:|---:|"]
    for name, label in RUNS:
        if name not in data or "agent" not in name:
            continue
        samples = {}
        for line in (results / name / "samples.jsonl").read_text().splitlines():
            row = json.loads(line)
            samples[row["task_id"]] = row["solution"]
        failed = [t for t, r in data[name].items() if not r["plus_pass"]]
        stub = [t for t in failed if samples[t].rstrip().endswith("pass")]
        abnormal = sum(data[name][t]["status"] != "ok" for t in stub)
        out.append(f"| {label} | {len(failed)} | {len(stub)} | {len(failed) - len(stub)} | {abnormal} |")

    examples = here / "examples.md"
    if examples.is_file():
        out += ["", examples.read_text().rstrip()]
    Path(args.out).write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
