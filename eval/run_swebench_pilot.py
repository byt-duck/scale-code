#!/usr/bin/env python3
"""Generate Scale Code patches for a small SWE-bench Verified pilot."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import time
from pathlib import Path

from datasets import load_dataset


DEFAULT_IDS = [
    "pytest-dev__pytest-7521",
    "pytest-dev__pytest-7982",
    "pytest-dev__pytest-6202",
    "pytest-dev__pytest-7205",
    "pytest-dev__pytest-7432",
]


def run(command: list[str], *, cwd: Path | None = None, timeout: float | None = None):
    return subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-code-repo", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--agent-python", default=str(Path(__file__).resolve().parents[1] / ".venv/bin/python"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--task-timeout", type=float, default=1800)
    parser.add_argument("--instance", action="append", dest="instances")
    args = parser.parse_args()

    scale_code = Path(args.scale_code_repo).resolve()
    work_root = Path(args.work_root).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    results_dir = work_root / "results"
    results_dir.mkdir(exist_ok=True)
    mirror = work_root / "pytest.git"

    dataset = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    by_id = {row["instance_id"]: row for row in dataset}
    instance_ids = args.instances or DEFAULT_IDS
    missing = [instance for instance in instance_ids if instance not in by_id]
    if missing:
        raise SystemExit(f"Unknown instances: {missing}")

    if not mirror.exists():
        run(["git", "clone", "--mirror", "https://github.com/pytest-dev/pytest.git", str(mirror)])

    def evaluate(instance_id: str) -> dict[str, object]:
        task = by_id[instance_id]
        task_root = work_root / "work" / instance_id
        if task_root.exists():
            shutil.rmtree(task_root)
        task_root.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--shared", str(mirror), str(task_root)])
        run(["git", "checkout", "--detach", task["base_commit"]], cwd=task_root)
        problem_file = results_dir / f"{instance_id}.problem.txt"
        problem_file.write_text(task["problem_statement"], encoding="utf-8")
        result_file = results_dir / f"{instance_id}.json"

        started = time.perf_counter()
        try:
            process = run(
                [
                    args.agent_python,
                    str(scale_code / "eval/swebench_agent_task.py"),
                    "--scale-code-repo", str(scale_code),
                    "--base-url", args.base_url,
                    "--instance", instance_id,
                    "--problem-file", str(problem_file),
                    "--max-turns", str(args.max_turns),
                    "--out", str(result_file),
                ],
                cwd=task_root,
                timeout=args.task_timeout,
            )
            result = json.loads(result_file.read_text(encoding="utf-8"))
            result["runner_stdout"] = process.stdout[-5000:]
            result["runner_stderr"] = process.stderr[-5000:]
        except subprocess.TimeoutExpired:
            result = {
                "instance_id": instance_id,
                "status": "timeout",
                "seconds": time.perf_counter() - started,
                "model_patch": "",
            }
            result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    all_results: dict[str, dict[str, object]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        future_map = {pool.submit(evaluate, instance): instance for instance in instance_ids}
        for future in concurrent.futures.as_completed(future_map):
            instance = future_map[future]
            try:
                result = future.result()
            except Exception as error:
                result = {
                    "instance_id": instance,
                    "status": "runner_error",
                    "error": f"{type(error).__name__}: {error}",
                    "model_patch": "",
                }
            all_results[instance] = result
            print(
                f"{instance}: {result.get('status')} "
                f"calls={result.get('model_calls')} seconds={result.get('seconds')}",
                flush=True,
            )

    predictions = work_root / "predictions.jsonl"
    with predictions.open("w", encoding="utf-8") as handle:
        for instance in instance_ids:
            result = all_results[instance]
            handle.write(json.dumps({
                "instance_id": instance,
                "model_patch": result.get("model_patch", ""),
                "model_name_or_path": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16+scale-code",
            }) + "\n")

    summary = {
        "dataset": "princeton-nlp/SWE-bench_Verified",
        "selection": "five pytest tasks with the smallest reference-patch line counts",
        "official_score": False,
        "instance_ids": instance_ids,
        "status_counts": {
            status: sum(result.get("status") == status for result in all_results.values())
            for status in sorted({str(result.get("status")) for result in all_results.values()})
        },
        "predictions": str(predictions),
    }
    (work_root / "generation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
