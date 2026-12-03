# SWE-bench Verified easy pilot

Run date: 2026-12-03

This is a five-task diagnostic pilot, not an official SWE-bench Verified score.
It evaluates the complete Scale Code harness on real repository issues rather
than isolated function completion.

## Setup

- Dataset: `princeton-nlp/SWE-bench_Verified`, test split
- Selection: the five `pytest-dev/pytest` instances with the smallest reference
  patch line counts (1--3 changed lines). The reference patches were used only
  to choose an intentionally easier diagnostic subset and were not shown to the
  agent.
- Model: `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`
- Server: vLLM 0.30.0, one H100, tensor parallel size 1, 32,768-token context,
  `max-num-seqs=8`
- Agent limit: 20 model calls per task, two tasks in parallel
- Agent memory: enabled for every task because each checkout was a Git root
- Grader: official SWE-bench v4.0.4, commit
  `c7c22a916c9215e709722bc5ab18df4062dc6248`, Docker-based evaluation

## Results

| Instance | Agent ending | Calls | Input tokens | Output tokens | Seconds | Changed lines | Official result |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pytest-dev__pytest-6202` | turn limit | 20 | 197,836 | 10,698 | 52.9 | 2 | Pass |
| `pytest-dev__pytest-7205` | normal | 5 | 21,700 | 1,357 | 7.8 | 2 | Pass |
| `pytest-dev__pytest-7432` | turn limit | 20 | 193,998 | 10,653 | 50.6 | 5 | Fail |
| `pytest-dev__pytest-7521` | turn limit | 20 | 178,572 | 6,699 | 34.3 | 0 | Fail (empty patch) |
| `pytest-dev__pytest-7982` | turn limit | 20 | 150,924 | 5,787 | 30.5 | 2 | Pass |

Resolved: **3/5 (60%)**. Four non-empty patches were graded; three resolved their
issues and one did not. One task produced no patch.

## Harness findings

- Repository tools add real value here: three generated source patches passed
  the official issue-specific and regression tests.
- Control flow remains the dominant problem. Four of five tasks reached the
  evaluation's 20-call cap, including two tasks whose patches were already
  correct.
- `pytest-dev__pytest-7521` spent 20 calls exploring the capture implementation
  and never edited a file.
- `pytest-dev__pytest-7432` added only a standalone reproduction test and never
  implemented the product fix.
- Every task attempted the unavailable `str_replace_editor` tool at least once,
  despite the system/tool descriptions. The harness returned an unknown-tool
  result and the model later recovered on the three passing patches, but those
  calls wasted budget.
- The five-task subset is deliberately easy and selected using reference-patch
  size, so 60% must not be compared with a full-dataset leaderboard score.

## Artifacts

The full generated patches, model traces, issue statements, and official grader
report are under:

`/mnt/scratch/palshraya/scale-code-swebench/pilot-v1/`

The official report is:

`nvidia__NVIDIA-Nemotron-3-Nano-30B-A3B-BF16+scale-code.scale_code_pilot_v1_v4.json`
