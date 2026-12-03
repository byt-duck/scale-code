## Reading the numbers

- **Run-to-run noise is large.** The two BF16 agent runs differ only by the tool-error fix, which touched 4 tasks, yet 31 of 140 tasks changed outcome between them (17 one way, 14 the other). Sampling is at the server defaults, so one run is one draw.
- **None of the three differences is statistically clear.** Exact two-sided sign tests on the tasks that changed: agent vs bare model 5 vs 12 (p = 0.14); FP8 vs BF16 11 vs 5 (p = 0.21); after vs before the fix 17 vs 14 (p = 0.72).
- **Quantization:** this test shows no quality loss from FP8 weights. It cannot show that FP8 is better.
- **Application layer:** the agent does not beat one plain model call on these single-function tasks, and it costs about 5 times the output tokens and 5 times the median latency. Most of its failures are sessions that end before the file is edited (table above), not wrong code.
- **Memory is off** in every run: the app enables memory only inside a git repository, and these task folders are not repositories.
- **Limits:** concurrency 4, at most 15 model calls per task, permission prompts answered "deny".

## Three representative examples (test set)

Transcripts are in `eval/results/<run>/transcripts/HumanEval_<n>.json`.

### 1. Success of the agent: HumanEval/116 `sort_array` (agent passes, bare model fails)

The docstring says to sort by the number of one-bits, but its own examples look like a plain sort.
- **Bare model:** returned `sorted(arr)` and failed the hidden tests.
- **Agent (BF16):** 12 model calls, 70.5 s. It ran both candidate orderings with the bash tool, ran `doctest`, saw that the docstring examples disagree with the text, and kept `sorted(arr, key=lambda x: (bin(x).count('1'), x))`, which passes.
- Running code let the agent choose between two readings; it also made this the slowest kind of task (the p95 latency).

### 2. Failure of the application layer: HumanEval/0 `has_close_elements` (bare model passes, agent fails)

- **Bare model:** correct in one call, 398 output tokens, 2.8 s.
- **Agent (BF16):** one model call that used all 8000 output tokens on reasoning and produced no tool call. `harness/agent_loop.py` ends the session whenever a response has no tool call, so `solution.py` was left as the `pass` placeholder after 54.7 s.
- This pattern (the session ends on a response with reasoning only, often cut off at the output-token limit) accounts for most never-edited failures. A fix in the loop would be to continue when a response is cut off or has no visible text; we did not make it, because changing the app after seeing test results would tune on the test set.

### 3. Failure of the model itself: HumanEval/163 `generate_integers` (all three systems fail)

The docstring asks for "the even digits between a and b"; the hidden tests expect the even numbers below 10 in that range.
- Bare model, agent on BF16 and agent on FP8 all wrote the same reading: every number in the range whose digits are all even. All three fail the same base test.
- Both agents ran their own checks (8 and 7 model calls), and the checks passed, because they tested their own reading. Tools cannot fix a misread specification.

### Other failures seen

- **Wrong tool arguments** (before the fix): `run_edit() got an unexpected keyword argument 'command'` ended the session on 4 test tasks. After the fix the error is returned to the model and no test task ends this way.
- **Context overflow:** on FP8, HumanEval/132 ended with a server error after 15 calls (prompt above the 32768-token window).
- **Turn limit:** 2 to 4 tasks per agent run stop at 15 model calls.
