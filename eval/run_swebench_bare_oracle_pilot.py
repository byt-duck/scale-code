#!/usr/bin/env python3
"""Run a one-call, no-tools SWE-bench baseline with oracle file localization."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path

import requests
from datasets import load_dataset
from unidiff import PatchSet


DEFAULT_IDS = [
    "pytest-dev__pytest-7521",
    "pytest-dev__pytest-7982",
    "pytest-dev__pytest-6202",
    "pytest-dev__pytest-7205",
    "pytest-dev__pytest-7432",
]


def source_at_commit(mirror: Path, commit: str, path: str) -> str:
    result = subprocess.run(
        ["git", f"--git-dir={mirror}", "show", f"{commit}:{path}"],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    )
    return result.stdout


def extract_diff(text: str) -> str:
    fenced = re.search(r"```(?:diff|patch)?\s*\n(.*?)```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("diff --git ")
    if start >= 0:
        candidate = candidate[start:]
    return candidate.strip() + "\n" if "diff --git " in candidate else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--mirror", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--instance", action="append", dest="instances")
    args = parser.parse_args()

    root = Path(args.work_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    mirror = Path(args.mirror).resolve()
    dataset = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
    by_id = {row["instance_id"]: row for row in dataset}
    ids = args.instances or DEFAULT_IDS

    def generate(instance_id: str) -> dict[str, object]:
        task = by_id[instance_id]
        paths = [patched.path for patched in PatchSet(task["patch"])]
        files = []
        for path in paths:
            try:
                content = source_at_commit(mirror, task["base_commit"], path)
            except subprocess.CalledProcessError:
                continue
            files.append(f"File: {path}\n```python\n{content}\n```")
        prompt = (
            "Solve the repository issue below in one response. You have no tools. "
            "The relevant pre-change source files are supplied after the issue. "
            "Return only a unified git diff beginning with `diff --git`; do not "
            "explain the answer and do not add tests unless the issue requires it.\n\n"
            f"Issue:\n{task['problem_statement']}\n\n"
            + "\n\n".join(files)
        )
        started = time.perf_counter()
        response = requests.post(
            args.base_url.rstrip("/") + "/v1/messages",
            headers={"x-api-key": "local", "anthropic-version": "2023-06-01"},
            json={
                "model": "model",
                "max_tokens": 8000,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=900,
        )
        response.raise_for_status()
        payload = response.json()
        text = "".join(
            block.get("text", "")
            for block in payload.get("content", [])
            if block.get("type") == "text"
        )
        usage = payload.get("usage", {})
        return {
            "instance_id": instance_id,
            "status": "ok",
            "seconds": time.perf_counter() - started,
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "oracle_paths": paths,
            "raw_text": text,
            "model_patch": extract_diff(text),
        }

    results: dict[str, dict[str, object]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        future_map = {pool.submit(generate, instance): instance for instance in ids}
        for future in concurrent.futures.as_completed(future_map):
            instance = future_map[future]
            try:
                result = future.result()
            except Exception as error:
                result = {
                    "instance_id": instance,
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "model_patch": "",
                }
            results[instance] = result
            (root / f"{instance}.json").write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
            print(
                f"{instance}: {result['status']} "
                f"patch_chars={len(str(result.get('model_patch', '')))}",
                flush=True,
            )

    predictions = root / "predictions.jsonl"
    with predictions.open("w", encoding="utf-8") as handle:
        for instance in ids:
            handle.write(json.dumps({
                "instance_id": instance,
                "model_patch": results[instance].get("model_patch", ""),
                "model_name_or_path": "Nemotron-3-Nano-30B-A3B-BF16+bare-oracle-files",
            }) + "\n")
    print(predictions)


if __name__ == "__main__":
    main()
