# Assignment 4 starter kit

Workload capture, load generation, and frontier plotting for the Task 1 serving study.

| File | What it does |
|---|---|
| `loadgen.py` | Replays recorded requests at a fixed rate (open loop) and writes per-request timings to a CSV. |
| `plot_frontier.py` | Turns those CSVs into the frontier plot and the results table. |
| `tasks.jsonl` | Realistic user actions for the scale-code agent. These are inputs, not the replay workload. |
| `capture_workload.py` | Runs those tasks through the existing agent and records every model call in `requests.jsonl`. |
| `run_loads.sh` | Thin launcher for scans and measured sweeps using the course `loadgen.py`. |

You may modify these scripts or replace them with your own tools, as long as the load is open-loop and you record the metrics the handout asks for.

## Setup

```bash
pip install aiohttp matplotlib
```

In this repository, the dependencies are already installed in `.venv`. Run
the following commands from `/home/palshraya/scale-code`.

## 1. Record your workload

`loadgen.py` reads a JSONL file with one chat-completions request body per line, exactly as your application sends it to the model server:

```json
{"model": "my-model", "messages": [{"role": "user", "content": "..."}], "max_tokens": 256, "temperature": 0}
```

The simplest way to produce this file is to log the request body in your application wherever it calls the model, then run the application on realistic inputs. Record at least 50 distinct requests. If one user action triggers several model calls, record each call. Fields such as `tools` and `response_format` are passed through unchanged.

A run sends far more requests than you recorded, so each recorded request is replayed many times. An exact repeat would be answered from the server's prefix cache and look faster than real traffic. To prevent this, the load generator puts a short unique tag at the start of the last message of every request it sends. Everything before that message (the system prompt and earlier turns) is unchanged, so prefixes your application really shares are still reused. `--no-unique-tag` turns this off.

The servers speak the OpenAI chat-completions format, but nothing is sent to OpenAI and no OpenAI account or key is needed. `--url` points at your own vLLM, SGLang, or TensorRT-LLM server.

### Scale-code workload

Start vLLM, then run:

```bash
.venv/bin/python starter/capture_workload.py --fresh
```

`tasks.jsonl` contains user actions. `capture_workload.py` calls the unchanged
`starter/baseline_agent_loop.py` for each action and records every call to
`client.messages.create()`, including follow-up calls after tool results. It
converts those calls to the OpenAI chat-completions bodies consumed by
`loadgen.py`.

The outputs are:

- `requests.jsonl`: the workload, one request body per line and no metadata wrapper.
- `requests_manifest.jsonl`: request hash and source task for provenance.

The capture stops after at least 50 canonically distinct requests from at least
10 different user actions. Confirm the request count with:

```bash
wc -l starter/requests.jsonl
```

## 2. Run a load sweep

Start one serving configuration. First find roughly where your SLO breaks, using short runs at widely spaced rates:

```bash
for rate in 1 2 4 8 16 32; do
  python loadgen.py --url http://localhost:8000/v1 --requests my_requests.jsonl \
      --rate $rate --duration 30 --num-requests 50 --out scan/A_rate$rate.csv
done
```

Then measure five or more rates, most of them near that point. If the scan broke between 8 and 16, for example:

```bash
for rate in 2 6 8 10 12 14 16; do
  python loadgen.py --url http://localhost:8000/v1 --requests my_requests.jsonl \
      --rate $rate --out results/A_rate$rate.csv
done
```

For scale-code, the thin launcher runs the same commands and keeps scans and
measured results separate:

```bash
# Short exploratory scan: 0.2 through 2.0 requests/second in 0.2-RPS steps.
starter/run_loads.sh scan A 0.2 0.4 0.6 0.8 1.0 1.2 1.4 1.6 1.8 2.0

# Full Task 1B measurements at nine load levels. Each rate uses the starter
# defaults of at least 120 measured seconds and at least 200 measured requests.
starter/run_loads.sh measure A 0.4 0.6 0.8 1.0 1.2 1.4 1.6 1.8 2.0
```

This denser sweep covers light load, the previously observed SLO boundary near
1.5 requests/second, and overload. If the scan shows that the boundary lies
outside this range, extend the range before starting the full measurements.

`A` is the result prefix. Use `B` and `C` for the other configurations. The
URL, workload, model alias, and Python interpreter can be overridden with
`BENCHMARK_URL`, `REQUESTS_FILE`, `MODEL_ID`, and `PYTHON`.

Repeat with a different file prefix (`B_`, `C_`) for each configuration. Keep the scan files out of the `results/` folder so they are not plotted.

- `--rate` is the offered load in requests per second. The useful range depends on your model, your workload, and how many GPUs the configuration uses, which is why the scan comes first.
- Each run sends requests for 120 seconds after a 15-second warm-up (`--duration`, `--warmup-seconds`). At low rates it runs longer, until it has sent 200 measured requests (`--num-requests`). Short runs at high rates never reach steady state, so do not shorten the measured runs.
- If a configuration runs several replicas, give every replica's URL, separated by commas: `--url http://localhost:8000/v1,http://localhost:8001/v1`. The load generator rotates between them. You can instead put your own load balancer in front of the replicas and pass its URL. Your application needs to spread its requests across the replicas in the same way.
- Arrivals are Poisson by default (`--arrival uniform` gives evenly spaced requests).
- Run the load generator on a machine with spare CPU. If it prints a warning that requests were sent behind schedule, the client is the bottleneck and that run should be discarded.
- Keep the reasoning setting the same for every configuration. If your application turns reasoning off (for example with `chat_template_kwargs`), that setting is part of each recorded request and is replayed as recorded.

## 3. Plot the frontier

```bash
python plot_frontier.py \
    --config "A (baseline):8:results/A_*.csv" \
    --config "B:8:results/B_*.csv" \
    --config "C:8:results/C_*.csv" \
    --slo-ttft 2.0 --slo-speed 20 --out frontier.png
```

For the one-GPU scale-code baseline, run from the repository root:

```bash
.venv/bin/python starter/plot_frontier.py \
    --config "A (baseline):1:starter/results/A_*.csv" \
    --slo-ttft 2.0 --slo-speed 20 \
    --out starter/frontier.png \
    --table starter/frontier_table.csv
```

Each `--config` is `LABEL:NUM_GPUS:GLOB`. `NUM_GPUS` is the number of GPUs that configuration uses, so throughput is reported per GPU. Set it separately for each configuration. Count every GPU the configuration serves from, across all of its replicas: one server on two GPUs gets 2, and four single-GPU replicas get 4. The script writes `frontier.png` and `frontier_table.csv`, and prints the best measured point that meets your SLO.

## How the metrics are computed

| Metric | Definition |
|---|---|
| TTFT | Time from sending the request to the first streamed output chunk. With reasoning on, this is the first reasoning token, so the user waits longer than TTFT for visible text. |
| TPOT | (time of last chunk − time of first chunk) / (output tokens − 1). |
| Per-user speed | 1 / (p95 TPOT). |
| Throughput per GPU | Output tokens of completed requests / (last completion − first measured send) / GPUs. |
| Output tokens | `usage.completion_tokens` from the server when available, otherwise the number of streamed chunks. |

Reasoning tokens and tool-call fragments count as output. Failed and timed-out requests are kept in the CSV and count as infinitely slow in the TTFT percentiles, so a configuration cannot look better by dropping requests.
