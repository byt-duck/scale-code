## Reading the numbers

- **Completion-gate rerun (post-hoc regression):** after adding recovery for reasoning-only responses, requiring a real file edit, and requiring successful post-edit validation, the harness passed 133/140 HumanEval+ tasks (95.0% ± 1.8) and 136/140 base tasks (97.1% ± 1.4). It improved by 9.3 points over the original BF16 harness: 14 tasks changed from fail to pass and one changed from pass to fail (exact paired sign test p = 0.00098).
- **Comparison with the bare BF16 model:** the repaired harness improved by 4.3 points: 8 tasks changed from fail to pass and 2 changed from pass to fail. That numerical improvement is not statistically clear in this 140-task sample (exact paired sign test p = 0.109).
- **Reliability and cost:** only one repaired run failed without editing the file, compared with 11 for the original BF16 harness. The repaired harness had 138 normal completions, one turn-limit completion, and one incomplete-no-change result. Its p50/p95 latency was 17.6/70.4 seconds, with 8.3 model calls and 3,568 output tokens per task on average.
- **Evaluation caveat:** the completion behavior was changed after inspecting failures on this same test set. Treat this rerun as engineering regression evidence, not as an unbiased held-out estimate of generalization.
- **Run-to-run noise is large.** The two BF16 agent runs differ only by the tool-error fix, which touched 4 tasks, yet 31 of 140 tasks changed outcome between them (17 one way, 14 the other). Sampling is at the server defaults, so one run is one draw.
- **In the original evaluation, none of the three differences was statistically clear.** Exact two-sided sign tests on the tasks that changed: agent vs bare model 5 vs 12 (p = 0.14); FP8 vs BF16 11 vs 5 (p = 0.21); after vs before the fix 17 vs 14 (p = 0.72).
- **Quantization:** this test shows no quality loss from FP8 weights. It cannot show that FP8 is better.
- **Application layer:** the original agent did not beat one plain model call on these single-function tasks. The repaired harness now beats it numerically, but remains much more expensive: about 4.2 times the output tokens and 4.9 times the median latency of the bare run.
- **Memory is off** in every run: the app enables memory only inside a git repository, and these task folders are not repositories.
- **Limits:** concurrency 4, at most 15 model calls per task, permission prompts answered "deny".

## Three representative examples (test set)

Transcripts are in `eval/results/<run>/transcripts/HumanEval_<n>.json`.

### 1. Success of the agent: HumanEval/116 `sort_array` (agent passes, bare model fails)

The docstring says to sort by the number of one-bits, but its own examples look like a plain sort.
- **Bare model:** returned `sorted(arr)` and failed the hidden tests.
- **Agent (BF16):** 12 model calls, 70.5 s. It ran both candidate orderings with the bash tool, ran `doctest`, saw that the docstring examples disagree with the text, and kept `sorted(arr, key=lambda x: (bin(x).count('1'), x))`, which passes.
- Running code let the agent choose between two readings; it also made this the slowest kind of task (the p95 latency).

### 2. Completion recovery: HumanEval/0 `has_close_elements`

- **Bare model:** correct in one call, 398 output tokens, 2.8 s.
- **Original agent (BF16):** one model call used all 8000 output tokens on reasoning and produced no tool call. The old loop ended immediately, leaving `solution.py` as the `pass` placeholder after 54.7 s.
- **Repaired agent (BF16):** detected the incomplete response, continued, edited the file, ran validation, and passed both base and HumanEval+ tests in 8 model calls, 2,284 output tokens, and 16.3 s.
- This is a direct regression test for the new completion gate. Because the repair was informed by the earlier test failure, it should not be presented as fresh held-out evidence.

### 3. Failure of the model itself: HumanEval/163 `generate_integers` (all three systems fail)

The docstring asks for "the even digits between a and b"; the hidden tests expect the even numbers below 10 in that range.
- Bare model, agent on BF16 and agent on FP8 all wrote the same reading: every number in the range whose digits are all even. All three fail the same base test.
- Both agents ran their own checks (8 and 7 model calls), and the checks passed, because they tested their own reading. Tools cannot fix a misread specification.

### Other failures seen

- **Wrong tool arguments** (before the fix): `run_edit() got an unexpected keyword argument 'command'` ended the session on 4 test tasks. After the fix the error is returned to the model and no test task ends this way.
- **Context overflow:** on FP8, HumanEval/132 ended with a server error after 15 calls (prompt above the 32768-token window).
- **Turn limit:** 2 to 4 tasks per agent run stop at 15 model calls.
