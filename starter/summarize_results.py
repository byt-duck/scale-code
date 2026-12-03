#!/usr/bin/env python3
"""Summarize every measured sweep in starter/results/ into Markdown and CSV.

Metrics follow starter/plot_frontier.py and the handout: failures and timeouts
stay in the percentiles as infinitely slow, TPOT = (t_last - t_first)/(N_out - 1),
per-user speed = 1 / p95 TPOT, throughput = output tokens of completed requests
/ (last completion - first measured send) / GPUs.
"""
import argparse
import csv
import glob
import json
import math
import os
import re

INF = float("inf")


def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[max(0, math.ceil(q / 100.0 * len(s)) - 1)]


def load_level(path, gpus):
    rows = [r for r in csv.DictReader(open(path)) if r["warmup"] == "0"]
    ok = [r for r in rows if r["status"] == "ok"]
    ttft = [float(r["ttft_s"]) if r["status"] == "ok" else INF for r in rows]
    tpot = [float(r["tpot_s"]) for r in ok if r["tpot_s"]] + [INF] * (len(rows) - len(ok))
    start = min(float(r["sent_s"]) for r in rows)
    end = max((float(r["sent_s"]) + float(r["latency_s"]) for r in ok), default=start)
    tokens = sum(int(r["output_tokens"]) for r in ok)
    p95_tpot = pct(tpot, 95)
    return {
        "rate": float(rows[0]["rate_rps"]),
        "requests": len(rows),
        "completed": len(ok),
        "failed": sum(r["status"] == "error" for r in rows),
        "timed_out": sum(r["status"] == "timeout" for r in rows),
        "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95),
        "tpot_p50_ms": pct(tpot, 50) * 1e3, "tpot_p95_ms": p95_tpot * 1e3,
        "speed": 1.0 / p95_tpot if p95_tpot and p95_tpot != INF else 0.0,
        "throughput": tokens / (end - start) / gpus if end > start else 0.0,
    }


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=os.path.join(here, "results"))
    p.add_argument("--configs", default=os.path.join(here, "configs.json"))
    p.add_argument("--slo-ttft", type=float, default=2.0)
    p.add_argument("--slo-speed", type=float, default=105.0)
    p.add_argument("--out-md", default=os.path.join(here, "ALL_CONFIGS_RESULTS.md"))
    p.add_argument("--out-csv", default=os.path.join(here, "all_configs_table.csv"))
    args = p.parse_args()

    configs = {k: v for k, v in json.load(open(args.configs)).items() if not k.startswith("_")}
    levels = {}
    for path in glob.glob(os.path.join(args.results, "*_rate*.csv")):
        label = re.match(r"(.+)_rate", os.path.basename(path)).group(1)
        if label not in configs:
            continue
        lv = load_level(path, configs[label]["gpus"])
        lv["meets"] = lv["ttft_p95"] <= args.slo_ttft and lv["speed"] >= args.slo_speed
        levels.setdefault(label, []).append(lv)

    fields = ["config", "rate", "requests", "completed", "failed", "timed_out", "ttft_p50", "ttft_p95",
              "tpot_p50_ms", "tpot_p95_ms", "speed", "throughput", "meets"]
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for label in configs:
            for lv in sorted(levels.get(label, []), key=lambda x: x["rate"]):
                w.writerow([label] + [round(lv[k], 4) if isinstance(lv[k], float) else lv[k] for k in fields[1:]])

    out = ["# All serving configurations: measured results", "",
           f"SLO: p95 TTFT <= {args.slo_ttft:g} s and p95 output speed >= {args.slo_speed:g} tokens/s/user.",
           "Each row of the first table is the highest tested rate that meets the SLO.", "",
           "| Config | Change from A | GPUs | Changes outputs | Levels | Best SLO rate (req/s) | Throughput (tokens/s/GPU) | p95 TTFT (s) | p95 TPOT (ms) | p95 speed (tokens/s/user) |",
           "|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|"]
    for label, cfg in configs.items():
        lvls = levels.get(label)
        if not lvls:
            continue
        good = [lv for lv in lvls if lv["meets"]]
        best = max(good, key=lambda x: x["rate"]) if good else None
        tail = (f"{best['rate']:g} | {best['throughput']:.1f} | {best['ttft_p95']:.3f} | {best['tpot_p95_ms']:.3f} | {best['speed']:.1f}"
                if best else "none | - | - | - | -")
        out.append(f"| {label} | {cfg['change']} | {cfg['gpus']} | {'yes' if cfg['changes_outputs'] else 'no'} | {len(lvls)} | {tail} |")
    for label, cfg in configs.items():
        lvls = sorted(levels.get(label, []), key=lambda x: x["rate"])
        if not lvls:
            continue
        out += ["", f"## {label}: {cfg['change']}", "", f"Engine: {cfg['engine']}. GPUs: {cfg['gpus']}. Launch settings: `{cfg['flags'] or 'defaults'}`.", "",
                "| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
        for lv in lvls:
            out.append(f"| {lv['rate']:g} | {lv['completed']} | {lv['failed']} | {lv['timed_out']} | {lv['ttft_p50']:.3f} | {lv['ttft_p95']:.3f} | "
                       f"{lv['tpot_p50_ms']:.3f} | {lv['tpot_p95_ms']:.3f} | {lv['speed']:.1f} | {lv['throughput']:.1f} | {'Yes' if lv['meets'] else 'No'} |")
    open(args.out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out[: 6 + len(configs)]))


if __name__ == "__main__":
    main()
