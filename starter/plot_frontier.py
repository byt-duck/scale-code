#!/usr/bin/env python3
"""Frontier plot and results table from loadgen.py CSV files.

Each --config is LABEL:NUM_GPUS:GLOB, where GLOB matches one CSV per load level.

Example:
    python plot_frontier.py \
        --config "A (baseline):8:results/A_*.csv" \
        --config "B:8:results/B_*.csv" \
        --config "C:8:results/C_*.csv" \
        --slo-ttft 2.0 --slo-speed 20 --out frontier.png

Requires: matplotlib
"""
import argparse
import csv
import glob
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#6B7280", "#003262", "#C4820E", "#2E7D32", "#8E24AA"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", action="append", required=True, metavar="LABEL:NUM_GPUS:GLOB",
                   help="One serving configuration; repeat for each configuration")
    p.add_argument("--slo-ttft", type=float, required=True, help="p95 TTFT budget in seconds")
    p.add_argument("--slo-speed", type=float, required=True, help="Minimum per-user output speed in tokens/s")
    p.add_argument("--out", default="frontier.png", help="Output figure (default frontier.png)")
    p.add_argument("--table", default="frontier_table.csv", help="Output results table (default frontier_table.csv)")
    return p.parse_args()


def percentile(values, q):
    """Nearest-rank percentile; works with float('inf') entries."""
    if not values:
        return float("nan")
    s = sorted(values)
    return s[max(0, math.ceil(q / 100.0 * len(s)) - 1)]


def summarize_file(path, gpus):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["warmup"] == "0"]
    if not rows:
        return None
    ok = [r for r in rows if r["status"] == "ok"]
    # Failed and timed-out requests count as infinitely slow.
    ttfts = [float(r["ttft_s"]) if r["status"] == "ok" else float("inf") for r in rows]
    tpots = [float(r["tpot_s"]) for r in ok if r["tpot_s"]]
    s = {
        "file": path,
        "rate_rps": float(rows[0]["rate_rps"]),
        "requests": len(rows),
        "failed": len(rows) - len(ok),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "tpot_p50_ms": percentile(tpots, 50) * 1000 if tpots else float("nan"),
        "tpot_p95_ms": percentile(tpots, 95) * 1000 if tpots else float("nan"),
        "speed_tok_s_user": 1.0 / percentile(tpots, 95) if tpots else 0.0,
        "throughput_tok_s_gpu": 0.0,
    }
    if ok:
        start = min(float(r["sent_s"]) for r in rows)
        end = max(float(r["sent_s"]) + float(r["latency_s"]) for r in ok)
        tokens = sum(int(r["output_tokens"]) for r in ok)
        s["throughput_tok_s_gpu"] = tokens / (end - start) / gpus
    return s


def main():
    args = parse_args()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    table, best = [], None

    for i, spec in enumerate(args.config):
        try:
            label, gpus, pattern = spec.split(":", 2)
            gpus = int(gpus)
        except ValueError:
            raise SystemExit(f"Bad --config '{spec}'. Expected LABEL:NUM_GPUS:GLOB")
        files = sorted(glob.glob(pattern))
        if not files:
            raise SystemExit(f"No files match {pattern}")
        points = sorted(filter(None, (summarize_file(f, gpus) for f in files)), key=lambda s: s["rate_rps"])
        color = COLORS[i % len(COLORS)]
        ax.plot([p["speed_tok_s_user"] for p in points], [p["throughput_tok_s_gpu"] for p in points],
                "-", color=color, lw=1.6, label=label, zorder=2)
        for p in points:
            p["config"] = label
            p["ttft_ok"] = p["ttft_p95_s"] <= args.slo_ttft
            p["meets_slo"] = p["ttft_ok"] and p["speed_tok_s_user"] >= args.slo_speed
            ax.plot(p["speed_tok_s_user"], p["throughput_tok_s_gpu"], "o", ms=6, color=color,
                    mfc=color if p["ttft_ok"] else "white", zorder=3)
            ax.annotate(f"{p['rate_rps']:g}", (p["speed_tok_s_user"], p["throughput_tok_s_gpu"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=7, color=color)
            if p["meets_slo"] and (best is None or p["throughput_tok_s_gpu"] > best["throughput_tok_s_gpu"]):
                best = p
            table.append(p)

    ax.axvline(args.slo_speed, color="0.4", ls="--", lw=1, zorder=1)
    ax.text(args.slo_speed, 1.01, f" SLO: {args.slo_speed:g} tok/s per user", transform=ax.get_xaxis_transform(),
            fontsize=8, color="0.3", va="bottom")
    if best:
        ax.plot(best["speed_tok_s_user"], best["throughput_tok_s_gpu"], "o", ms=13, mfc="none", mec="black",
                mew=1.4, zorder=4, label="best point meeting the SLO")
    ax.set_xlabel("Per-user output speed, 1 / p95 TPOT (tokens/s per user)")
    ax.set_ylabel("Output throughput per GPU (tokens/s)")
    # Zoom to the measured frontier while keeping the SLO line visible. Starting
    # at zero makes configurations with similar high per-user speeds bunch into
    # a narrow strip at the right edge of the figure.
    x_values = [p["speed_tok_s_user"] for p in table] + [args.slo_speed]
    x_low, x_high = min(x_values), max(x_values)
    x_padding = max((x_high - x_low) * 0.08, 1.0)
    ax.set_xlim(max(0, x_low - x_padding), x_high + x_padding)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.text(0.01, 0.01, f"Numbers beside markers are offered load in req/s. Hollow markers: p95 TTFT above "
             f"{args.slo_ttft:g}s.", fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, dpi=200)

    cols = ["config", "rate_rps", "requests", "failed", "ttft_p50_s", "ttft_p95_s", "tpot_p50_ms", "tpot_p95_ms",
            "speed_tok_s_user", "throughput_tok_s_gpu", "meets_slo"]
    with open(args.table, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for p in table:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()})

    print(f"{'config':<16}{'req/s':>7}{'failed':>8}{'TTFT p95':>10}{'TPOT p95':>10}{'tok/s/user':>12}{'tok/s/GPU':>11}  SLO")
    for p in table:
        print(f"{p['config']:<16}{p['rate_rps']:>7g}{p['failed']:>8}{p['ttft_p95_s']:>9.2f}s{p['tpot_p95_ms']:>8.1f}ms"
              f"{p['speed_tok_s_user']:>12.1f}{p['throughput_tok_s_gpu']:>11.1f}  {'yes' if p['meets_slo'] else 'no'}")
    if best:
        print(f"\nBest point meeting the SLO: {best['config']} at {best['rate_rps']:g} req/s "
              f"({best['throughput_tok_s_gpu']:.1f} tok/s per GPU)")
    else:
        print("\nNo measured point meets the SLO.")
    print(f"wrote {args.out} and {args.table}")


if __name__ == "__main__":
    main()
