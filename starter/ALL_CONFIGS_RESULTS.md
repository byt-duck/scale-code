# All serving configurations: measured results

SLO: p95 TTFT <= 2 s and p95 output speed >= 105 tokens/s/user.
Each row of the first table is the highest tested rate that meets the SLO.

| Config | Change from A | GPUs | Changes outputs | Levels | Best SLO rate (req/s) | Throughput (tokens/s/GPU) | p95 TTFT (s) | p95 TPOT (ms) | p95 speed (tokens/s/user) |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| A | baseline (max-num-seqs 8, tensor parallel 1, BF16) | 1 | no | 8 | 1.1 | 502.7 | 0.570 | 9.293 | 107.6 |
| A2 | none: repeat of A run beside the other sweeps (control) | 1 | no | 8 | 1 | 436.0 | 0.337 | 9.504 | 105.2 |
| B | engine: SGLang instead of vLLM | 1 | no | 13 | 0.4 | 189.5 | 0.257 | 9.012 | 111.0 |
| C | max-num-seqs 8 -> 32 | 1 | no | 13 | 0.8 | 419.8 | 0.154 | 9.494 | 105.3 |
| D | max-num-seqs 8 -> 64 | 1 | no | 13 | 0.8 | 393.8 | 0.157 | 9.227 | 108.4 |
| E | tensor parallel 1 -> 2 (2 GPUs) | 2 | no | 12 | 1.8 | 406.3 | 1.397 | 6.505 | 153.7 |
| F | max-num-seqs 8 -> 12 | 1 | no | 8 | 0.8 | 364.0 | 0.209 | 9.161 | 109.2 |
| G | max-num-seqs 8 -> 16 | 1 | no | 8 | 0.8 | 356.2 | 0.165 | 8.905 | 112.3 |
| H | prefill chunk (max-num-batched-tokens) 8192 -> 2048 | 1 | no | 8 | 0.8 | 357.7 | 0.358 | 9.461 | 105.7 |
| I | performance-mode balanced -> interactivity | 1 | no | 8 | 1.1 | 503.4 | 0.616 | 9.434 | 106.0 |
| J | performance-mode balanced -> throughput | 1 | no | 8 | 0.8 | 371.4 | 0.213 | 9.080 | 110.1 |
| K | max-num-seqs 8 -> 10 | 1 | no | 8 | 0.8 | 381.5 | 0.214 | 9.235 | 108.3 |
| L | Mamba backend triton -> flashinfer | 1 | no | 8 | 1 | 481.2 | 0.197 | 9.496 | 105.3 |
| M | weights BF16 -> FP8 per-tensor (online quantization) | 1 | yes | 13 | 2 | 834.9 | 1.440 | 8.134 | 122.9 |
| N | API server processes 1 -> 2 | 1 | no | 8 | 1 | 429.5 | 0.247 | 9.446 | 105.9 |
| O | weights BF16 -> FP8 per-block (online quantization) | 1 | yes | 8 | 1.5 | 586.7 | 0.741 | 7.409 | 135.0 |
| P | KV cache BF16 -> FP8 | 1 | yes | 8 | 0.8 | 377.0 | 0.398 | 9.195 | 108.8 |
| R | stream-interval 1 -> 4 | 1 | no | 8 | 1.1 | 448.8 | 0.327 | 9.430 | 106.0 |
| S | Mamba cache mode align -> all (falls back to the V1 model runner) | 1 | no | 8 | none | - | - | - | - |
| T | max-num-seqs 8 -> 6 | 1 | no | 8 | none | - | - | - | - |
| V | optimization-level 2 -> 3 | 1 | no | 8 | 0.8 | 366.3 | 0.181 | 9.102 | 109.9 |
| W | prefill chunk (max-num-batched-tokens) 8192 -> 16384 | 1 | no | 8 | 1.1 | 467.1 | 0.903 | 9.414 | 106.2 |
| X | weights BF16 -> FP8 per-channel (online quantization) | 1 | yes | 8 | 1.2 | 580.1 | 0.735 | 6.971 | 143.4 |
| Y | weights BF16 -> MXFP8 (online quantization) | 1 | yes | 8 | 1.8 | 825.6 | 1.439 | 8.207 | 121.9 |
| Z | weights BF16 -> INT8 per-channel, weight only (online quantization) | 1 | yes | 8 | 1.8 | 795.8 | 1.529 | 8.082 | 123.7 |
| M12 | FP8 per-tensor weights AND max-num-seqs 8 -> 12 | 1 | yes | 7 | none | - | - | - | - |
| M2 | FP8 per-tensor weights, repeat of M at finer rates | 1 | yes | 6 | 1.8 | 755.9 | 1.223 | 7.693 | 130.0 |
| A3 | none: second repeat of A (control) | 1 | no | 10 | 0.95 | 422.8 | 0.193 | 9.286 | 107.7 |
| AA | Mamba SSM state cache float32 -> bfloat16 | 1 | yes | 8 | 0.8 | 379.2 | 0.306 | 9.328 | 107.2 |
| AB | async scheduling on -> off (switches off a default; diagnostic only) | 1 | no | 8 | none | - | - | - | - |
| U | GPU memory utilization 0.90 -> 0.95 | 1 | no | 8 | 1 | 454.4 | 0.218 | 9.340 | 107.1 |
| RR4 | 4 replicas of A (one per GPU) behind round-robin dispatch | 4 | no | 7 | 4.4 | 491.0 | 0.170 | 9.322 | 107.3 |
| B2 | SGLang with the radix (prefix) cache off, which re-enables its overlap schedule (one change from B, two from A; diagnostic) (stopped early at user request) | 1 | no | 4 | none | - | - | - | - |
| Y2 | MXFP8 weights, repeat of Y at finer rates | 1 | yes | 6 | 1.8 | 802.7 | 0.936 | 7.823 | 127.8 |
| E4 | tensor parallel 1 -> 4 (4 GPUs) (stopped early at user request) | 4 | no | 5 | 2.5 | 273.7 | 0.733 | 6.721 | 148.8 |
| A4 | none: baseline control with 600 requests per rate (3x the starter minimum) (stopped early at user request) | 1 | no | 1 | 0.9 | 449.0 | 0.337 | 9.477 | 105.5 |

## A: baseline (max-num-seqs 8, tensor parallel 1, BF16)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `defaults`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 200 | 0 | 0 | 0.068 | 0.159 | 7.334 | 9.161 | 109.2 | 483.9 | Yes |
| 1.1 | 200 | 0 | 0 | 0.070 | 0.570 | 8.285 | 9.293 | 107.6 | 502.7 | Yes |
| 1.2 | 200 | 0 | 0 | 0.085 | 2.810 | 8.453 | 9.337 | 107.1 | 588.7 | No |
| 1.3 | 200 | 0 | 0 | 0.091 | 5.984 | 8.784 | 9.761 | 102.5 | 576.6 | No |
| 1.4 | 200 | 0 | 0 | 0.117 | 5.483 | 8.868 | 9.688 | 103.2 | 600.9 | No |
| 1.5 | 200 | 0 | 0 | 1.588 | 9.358 | 8.977 | 9.781 | 102.2 | 704.0 | No |
| 2 | 240 | 0 | 0 | 10.789 | 21.014 | 9.187 | 9.895 | 101.1 | 767.2 | No |
| 2.5 | 300 | 0 | 0 | 23.183 | 43.085 | 9.251 | 9.946 | 100.5 | 747.1 | No |

## A2: none: repeat of A run beside the other sweeps (control)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `defaults`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 200 | 0 | 0 | 0.086 | 0.337 | 7.194 | 9.504 | 105.2 | 436.0 | Yes |
| 1.1 | 200 | 0 | 0 | 0.091 | 1.453 | 7.868 | 9.603 | 104.1 | 490.9 | No |
| 1.2 | 200 | 0 | 0 | 0.088 | 1.807 | 8.350 | 10.031 | 99.7 | 465.1 | No |
| 1.3 | 200 | 0 | 0 | 0.110 | 2.036 | 8.912 | 10.006 | 99.9 | 568.8 | No |
| 1.4 | 200 | 0 | 0 | 0.738 | 5.581 | 8.976 | 10.070 | 99.3 | 675.6 | No |
| 1.5 | 200 | 0 | 0 | 0.133 | 3.369 | 8.960 | 9.939 | 100.6 | 609.1 | No |
| 2 | 240 | 0 | 0 | 20.289 | 38.715 | 9.273 | 10.304 | 97.1 | 772.2 | No |
| 2.5 | 300 | 0 | 0 | 34.595 | 71.011 | 9.261 | 10.470 | 95.5 | 740.8 | No |

## B: engine: SGLang instead of vLLM

Engine: SGLang 0.5.10.post1. GPUs: 1. Launch settings: `see sglang/start_sglang.sh`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.2 | 200 | 0 | 0 | 0.087 | 0.252 | 6.139 | 8.404 | 119.0 | 100.7 | Yes |
| 0.3 | 200 | 0 | 0 | 0.087 | 0.238 | 6.524 | 8.579 | 116.6 | 151.7 | Yes |
| 0.4 | 200 | 0 | 0 | 0.085 | 0.257 | 7.061 | 9.012 | 111.0 | 189.5 | Yes |
| 0.5 | 200 | 0 | 0 | 0.089 | 0.245 | 7.754 | 10.582 | 94.5 | 212.0 | No |
| 0.6 | 200 | 0 | 0 | 0.090 | 0.246 | 8.957 | 12.011 | 83.3 | 305.8 | No |
| 0.7 | 200 | 0 | 0 | 0.092 | 0.267 | 9.270 | 12.208 | 81.9 | 334.0 | No |
| 0.8 | 200 | 0 | 0 | 0.095 | 0.486 | 10.804 | 12.729 | 78.6 | 383.4 | No |
| 1 | 200 | 0 | 0 | 0.136 | 7.950 | 11.079 | 12.966 | 77.1 | 440.5 | No |
| 1.2 | 200 | 0 | 0 | 0.289 | 14.200 | 11.678 | 13.584 | 73.6 | 510.2 | No |
| 1.4 | 200 | 0 | 0 | 4.896 | 31.512 | 11.802 | 13.398 | 74.6 | 532.6 | No |
| 1.5 | 200 | 0 | 0 | 7.614 | 28.941 | 11.866 | 14.047 | 71.2 | 521.5 | No |
| 1.6 | 200 | 0 | 0 | 7.331 | 29.053 | 11.869 | 14.812 | 67.5 | 553.5 | No |
| 2 | 240 | 0 | 0 | 21.275 | 55.543 | 11.932 | 13.358 | 74.9 | 603.3 | No |

## C: max-num-seqs 8 -> 32

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_MAX_NUM_SEQS=32`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.4 | 200 | 0 | 0 | 0.075 | 0.149 | 4.291 | 6.453 | 155.0 | 187.2 | Yes |
| 0.5 | 200 | 0 | 0 | 0.080 | 0.150 | 4.647 | 6.823 | 146.6 | 262.2 | Yes |
| 0.6 | 200 | 0 | 0 | 0.082 | 0.158 | 5.125 | 6.807 | 146.9 | 262.5 | Yes |
| 0.7 | 200 | 0 | 0 | 0.079 | 0.158 | 5.912 | 8.090 | 123.6 | 302.6 | Yes |
| 0.8 | 199 | 1 | 0 | 0.078 | 0.154 | 6.732 | 9.494 | 105.3 | 419.8 | Yes |
| 0.9 | 200 | 0 | 0 | 0.082 | 0.165 | 7.277 | 10.754 | 93.0 | 447.4 | No |
| 1 | 200 | 0 | 0 | 0.078 | 0.160 | 8.067 | 11.590 | 86.3 | 449.5 | No |
| 1.1 | 200 | 0 | 0 | 0.080 | 0.161 | 7.570 | 12.197 | 82.0 | 458.3 | No |
| 1.2 | 200 | 0 | 0 | 0.084 | 0.166 | 8.973 | 12.318 | 81.2 | 533.8 | No |
| 1.3 | 200 | 0 | 0 | 0.083 | 0.172 | 9.138 | 14.037 | 71.2 | 624.6 | No |
| 1.5 | 200 | 0 | 0 | 0.087 | 0.169 | 10.434 | 13.833 | 72.3 | 626.6 | No |
| 2 | 240 | 0 | 0 | 0.093 | 0.195 | 13.300 | 16.630 | 60.1 | 840.4 | No |
| 3 | 360 | 0 | 0 | 0.111 | 0.554 | 18.270 | 20.498 | 48.8 | 1151.6 | No |

## D: max-num-seqs 8 -> 64

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_MAX_NUM_SEQS=64`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.4 | 200 | 0 | 0 | 0.076 | 0.156 | 4.268 | 6.356 | 157.3 | 193.2 | Yes |
| 0.5 | 200 | 0 | 0 | 0.081 | 0.167 | 4.447 | 6.710 | 149.0 | 234.6 | Yes |
| 0.6 | 200 | 0 | 0 | 0.082 | 0.166 | 5.467 | 7.520 | 133.0 | 289.4 | Yes |
| 0.7 | 200 | 0 | 0 | 0.086 | 0.171 | 6.155 | 9.222 | 108.4 | 339.1 | Yes |
| 0.8 | 200 | 0 | 0 | 0.078 | 0.157 | 6.500 | 9.227 | 108.4 | 393.8 | Yes |
| 0.9 | 200 | 0 | 0 | 0.087 | 0.178 | 6.468 | 10.971 | 91.1 | 420.7 | No |
| 1 | 200 | 0 | 0 | 0.080 | 0.161 | 7.240 | 10.326 | 96.8 | 442.1 | No |
| 1.1 | 200 | 0 | 0 | 0.083 | 0.169 | 8.460 | 11.781 | 84.9 | 529.5 | No |
| 1.2 | 200 | 0 | 0 | 0.085 | 0.174 | 8.930 | 12.049 | 83.0 | 559.8 | No |
| 1.3 | 200 | 0 | 0 | 0.087 | 0.189 | 9.874 | 13.637 | 73.3 | 575.8 | No |
| 1.5 | 200 | 0 | 0 | 0.089 | 0.172 | 9.805 | 14.703 | 68.0 | 634.9 | No |
| 2 | 240 | 0 | 0 | 0.094 | 0.180 | 13.693 | 16.520 | 60.5 | 859.3 | No |
| 3 | 360 | 0 | 0 | 0.103 | 0.211 | 18.523 | 20.822 | 48.0 | 1197.0 | No |

## E: tensor parallel 1 -> 2 (2 GPUs)

Engine: vLLM 0.30.0. GPUs: 2. Launch settings: `VLLM_TP=2 VLLM_GPU_ID=4,5`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 200 | 0 | 0 | 0.079 | 0.158 | 3.889 | 5.239 | 190.9 | 263.8 | Yes |
| 1.2 | 200 | 0 | 0 | 0.079 | 0.164 | 4.285 | 5.942 | 168.3 | 280.9 | Yes |
| 1.4 | 200 | 0 | 0 | 0.081 | 0.298 | 5.046 | 6.377 | 156.8 | 318.4 | Yes |
| 1.5 | 200 | 0 | 0 | 0.080 | 0.193 | 4.938 | 6.498 | 153.9 | 360.4 | Yes |
| 1.6 | 200 | 0 | 0 | 0.082 | 0.212 | 4.840 | 6.648 | 150.4 | 376.2 | Yes |
| 1.8 | 216 | 0 | 0 | 0.086 | 1.397 | 5.202 | 6.505 | 153.7 | 406.3 | Yes |
| 2 | 240 | 0 | 0 | 0.118 | 2.517 | 5.604 | 6.936 | 144.2 | 419.9 | No |
| 2.4 | 288 | 0 | 0 | 3.135 | 6.963 | 6.182 | 7.091 | 141.0 | 572.7 | No |
| 2.6 | 312 | 0 | 0 | 7.950 | 13.901 | 6.135 | 7.205 | 138.8 | 557.2 | No |
| 2.8 | 336 | 0 | 0 | 7.577 | 11.413 | 6.156 | 7.204 | 138.8 | 551.6 | No |
| 3 | 360 | 0 | 0 | 18.070 | 30.513 | 6.139 | 6.925 | 144.4 | 575.4 | No |
| 3.5 | 420 | 0 | 0 | 21.971 | 37.086 | 6.222 | 7.420 | 134.8 | 579.5 | No |

## F: max-num-seqs 8 -> 12

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_MAX_NUM_SEQS=12`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.085 | 0.209 | 6.527 | 9.161 | 109.2 | 364.0 | Yes |
| 1 | 200 | 0 | 0 | 0.084 | 0.183 | 7.284 | 10.241 | 97.6 | 450.1 | No |
| 1.1 | 200 | 0 | 0 | 0.084 | 0.196 | 8.260 | 12.032 | 83.1 | 510.8 | No |
| 1.2 | 200 | 0 | 0 | 0.093 | 1.066 | 9.673 | 12.576 | 79.5 | 628.5 | No |
| 1.3 | 200 | 0 | 0 | 0.096 | 0.800 | 9.410 | 13.526 | 73.9 | 583.8 | No |
| 1.4 | 200 | 0 | 0 | 0.095 | 0.792 | 10.009 | 12.569 | 79.6 | 614.9 | No |
| 1.5 | 200 | 0 | 0 | 0.108 | 3.570 | 11.712 | 12.972 | 77.1 | 730.9 | No |
| 2 | 240 | 0 | 0 | 0.626 | 4.078 | 12.280 | 13.582 | 73.6 | 785.8 | No |

## G: max-num-seqs 8 -> 16

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_MAX_NUM_SEQS=16`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.082 | 0.165 | 6.250 | 8.905 | 112.3 | 356.2 | Yes |
| 1 | 200 | 0 | 0 | 0.084 | 0.168 | 7.961 | 12.675 | 78.9 | 498.0 | No |
| 1.1 | 200 | 0 | 0 | 0.087 | 0.186 | 8.520 | 12.006 | 83.3 | 490.5 | No |
| 1.2 | 199 | 1 | 0 | 0.087 | 0.203 | 9.137 | 13.879 | 72.1 | 550.6 | No |
| 1.3 | 200 | 0 | 0 | 0.088 | 0.196 | 9.600 | 13.935 | 71.8 | 567.4 | No |
| 1.4 | 200 | 0 | 0 | 0.089 | 0.174 | 11.240 | 13.415 | 74.5 | 602.5 | No |
| 1.5 | 200 | 0 | 0 | 0.091 | 0.177 | 11.865 | 14.051 | 71.2 | 665.5 | No |
| 2 | 240 | 0 | 0 | 0.136 | 4.299 | 13.243 | 15.020 | 66.6 | 883.5 | No |

## H: prefill chunk (max-num-batched-tokens) 8192 -> 2048

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--max-num-batched-tokens 2048"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.088 | 0.358 | 6.685 | 9.461 | 105.7 | 357.7 | Yes |
| 1 | 200 | 0 | 0 | 0.095 | 1.173 | 7.838 | 10.650 | 93.9 | 461.8 | No |
| 1.1 | 200 | 0 | 0 | 0.105 | 3.110 | 8.045 | 10.803 | 92.6 | 473.5 | No |
| 1.2 | 200 | 0 | 0 | 0.119 | 8.352 | 8.305 | 10.670 | 93.7 | 508.9 | No |
| 1.3 | 200 | 0 | 0 | 0.239 | 13.058 | 9.154 | 12.551 | 79.7 | 657.0 | No |
| 1.4 | 200 | 0 | 0 | 1.250 | 14.550 | 9.231 | 12.035 | 83.1 | 664.5 | No |
| 1.5 | 200 | 0 | 0 | 0.164 | 9.182 | 9.039 | 12.172 | 82.2 | 589.3 | No |
| 2 | 240 | 0 | 0 | 9.970 | 29.149 | 9.523 | 11.313 | 88.4 | 727.2 | No |

## I: performance-mode balanced -> interactivity

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--performance-mode interactivity"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.083 | 0.204 | 5.569 | 7.840 | 127.5 | 350.4 | Yes |
| 1 | 200 | 0 | 0 | 0.089 | 3.802 | 7.362 | 9.753 | 102.5 | 551.2 | No |
| 1.1 | 200 | 0 | 0 | 0.087 | 0.616 | 7.354 | 9.434 | 106.0 | 503.4 | Yes |
| 1.2 | 199 | 1 | 0 | 0.096 | 5.910 | 7.811 | 10.172 | 98.3 | 556.2 | No |
| 1.3 | 200 | 0 | 0 | 0.096 | 4.142 | 7.782 | 9.485 | 105.4 | 573.0 | No |
| 1.4 | 200 | 0 | 0 | 1.431 | 9.885 | 8.919 | 10.285 | 97.2 | 706.1 | No |
| 1.5 | 200 | 0 | 0 | 1.681 | 6.204 | 8.952 | 10.146 | 98.6 | 664.6 | No |
| 2 | 240 | 0 | 0 | 12.177 | 26.658 | 9.252 | 10.124 | 98.8 | 760.7 | No |

## J: performance-mode balanced -> throughput

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--performance-mode throughput"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.089 | 0.213 | 6.662 | 9.080 | 110.1 | 371.4 | Yes |
| 1 | 200 | 0 | 0 | 0.089 | 0.181 | 6.948 | 9.655 | 103.6 | 425.2 | No |
| 1.1 | 200 | 0 | 0 | 0.093 | 4.924 | 8.253 | 9.869 | 101.3 | 516.4 | No |
| 1.2 | 200 | 0 | 0 | 0.090 | 1.856 | 8.536 | 9.894 | 101.1 | 553.3 | No |
| 1.3 | 200 | 0 | 0 | 0.106 | 2.810 | 8.552 | 9.986 | 100.1 | 533.8 | No |
| 1.4 | 200 | 0 | 0 | 0.173 | 4.799 | 9.003 | 10.085 | 99.2 | 669.6 | No |
| 1.5 | 200 | 0 | 0 | 2.289 | 9.812 | 9.238 | 10.085 | 99.2 | 720.7 | No |
| 2 | 240 | 0 | 0 | 13.031 | 32.701 | 9.390 | 10.503 | 95.2 | 761.7 | No |

## K: max-num-seqs 8 -> 10

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_MAX_NUM_SEQS=10`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.084 | 0.214 | 6.599 | 9.235 | 108.3 | 381.5 | Yes |
| 1 | 200 | 0 | 0 | 0.089 | 3.272 | 7.416 | 11.571 | 86.4 | 498.4 | No |
| 1.1 | 200 | 0 | 0 | 0.085 | 0.308 | 7.851 | 11.249 | 88.9 | 492.1 | No |
| 1.2 | 200 | 0 | 0 | 0.085 | 0.218 | 8.804 | 11.337 | 88.2 | 531.0 | No |
| 1.3 | 200 | 0 | 0 | 0.086 | 0.480 | 9.002 | 11.892 | 84.1 | 587.9 | No |
| 1.4 | 200 | 0 | 0 | 0.111 | 5.222 | 9.394 | 12.818 | 78.0 | 591.9 | No |
| 1.5 | 200 | 0 | 0 | 0.148 | 5.732 | 11.083 | 12.999 | 76.9 | 642.6 | No |
| 2 | 240 | 0 | 0 | 9.998 | 24.807 | 11.964 | 13.107 | 76.3 | 716.1 | No |

## L: Mamba backend triton -> flashinfer

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--mamba-backend flashinfer"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.083 | 0.184 | 6.220 | 9.052 | 110.5 | 380.1 | Yes |
| 1 | 200 | 0 | 0 | 0.084 | 0.197 | 8.103 | 9.496 | 105.3 | 481.2 | Yes |
| 1.1 | 200 | 0 | 0 | 0.083 | 0.210 | 8.181 | 9.918 | 100.8 | 478.4 | No |
| 1.2 | 200 | 0 | 0 | 0.102 | 2.778 | 8.697 | 9.781 | 102.2 | 562.0 | No |
| 1.3 | 200 | 0 | 0 | 0.107 | 5.498 | 8.526 | 9.938 | 100.6 | 562.5 | No |
| 1.4 | 200 | 0 | 0 | 2.703 | 16.344 | 9.021 | 10.054 | 99.5 | 712.9 | No |
| 1.5 | 200 | 0 | 0 | 0.120 | 5.247 | 8.854 | 9.741 | 102.7 | 581.0 | No |
| 2 | 240 | 0 | 0 | 13.245 | 31.545 | 9.184 | 10.041 | 99.6 | 768.1 | No |

## M: weights BF16 -> FP8 per-tensor (online quantization)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--quantization fp8_per_tensor"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.093 | 0.224 | 4.490 | 5.772 | 173.3 | 398.7 | Yes |
| 1 | 200 | 0 | 0 | 0.093 | 0.207 | 4.708 | 6.484 | 154.2 | 449.2 | Yes |
| 1.1 | 200 | 0 | 0 | 0.094 | 0.231 | 5.304 | 7.054 | 141.8 | 514.6 | Yes |
| 1.2 | 200 | 0 | 0 | 0.094 | 0.239 | 5.360 | 7.242 | 138.1 | 515.6 | Yes |
| 1.3 | 200 | 0 | 0 | 0.096 | 0.335 | 5.714 | 7.522 | 133.0 | 572.4 | Yes |
| 1.4 | 200 | 0 | 0 | 0.099 | 0.874 | 6.018 | 7.270 | 137.6 | 619.5 | Yes |
| 1.5 | 200 | 0 | 0 | 0.104 | 0.834 | 6.517 | 7.595 | 131.7 | 691.6 | Yes |
| 1.6 | 200 | 0 | 0 | 0.096 | 0.387 | 5.836 | 7.838 | 127.6 | 663.4 | Yes |
| 1.8 | 216 | 0 | 0 | 0.109 | 1.093 | 6.409 | 7.882 | 126.9 | 758.2 | Yes |
| 2 | 240 | 0 | 0 | 0.163 | 1.440 | 6.734 | 8.134 | 122.9 | 834.9 | Yes |
| 2.2 | 264 | 0 | 0 | 1.482 | 8.552 | 6.899 | 8.040 | 124.4 | 922.2 | No |
| 2.5 | 300 | 0 | 0 | 7.649 | 20.387 | 7.071 | 8.826 | 113.3 | 982.9 | No |
| 3 | 360 | 0 | 0 | 13.672 | 37.923 | 7.050 | 8.029 | 124.6 | 990.1 | No |

## N: API server processes 1 -> 2

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--api-server-count 2"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.084 | 0.170 | 6.102 | 8.591 | 116.4 | 362.0 | Yes |
| 1 | 200 | 0 | 0 | 0.084 | 0.247 | 6.756 | 9.446 | 105.9 | 429.5 | Yes |
| 1.1 | 200 | 0 | 0 | 0.086 | 0.602 | 7.089 | 9.847 | 101.6 | 420.2 | No |
| 1.2 | 200 | 0 | 0 | 0.088 | 2.047 | 8.820 | 9.682 | 103.3 | 553.6 | No |
| 1.3 | 200 | 0 | 0 | 0.110 | 3.332 | 8.932 | 10.381 | 96.3 | 597.0 | No |
| 1.4 | 200 | 0 | 0 | 1.209 | 6.594 | 9.061 | 10.359 | 96.5 | 691.1 | No |
| 1.5 | 200 | 0 | 0 | 0.113 | 4.558 | 8.957 | 10.148 | 98.5 | 596.4 | No |
| 2 | 240 | 0 | 0 | 10.612 | 33.004 | 9.168 | 10.057 | 99.4 | 783.6 | No |

## O: weights BF16 -> FP8 per-block (online quantization)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--quantization fp8_per_block"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.099 | 0.235 | 3.931 | 5.301 | 188.6 | 347.4 | Yes |
| 1 | 200 | 0 | 0 | 0.096 | 0.199 | 4.184 | 5.999 | 166.7 | 446.1 | Yes |
| 1.1 | 200 | 0 | 0 | 0.095 | 0.222 | 4.230 | 6.779 | 147.5 | 496.3 | Yes |
| 1.2 | 200 | 0 | 0 | 0.100 | 0.273 | 4.987 | 6.790 | 147.3 | 602.8 | Yes |
| 1.3 | 200 | 0 | 0 | 0.101 | 0.274 | 4.816 | 7.071 | 141.4 | 544.9 | Yes |
| 1.4 | 200 | 0 | 0 | 0.104 | 1.029 | 5.077 | 7.195 | 139.0 | 558.0 | Yes |
| 1.5 | 200 | 0 | 0 | 0.102 | 0.741 | 4.938 | 7.409 | 135.0 | 586.7 | Yes |
| 2 | 240 | 0 | 0 | 0.172 | 6.238 | 6.402 | 7.914 | 126.4 | 882.3 | No |

## P: KV cache BF16 -> FP8

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--kv-cache-dtype fp8"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.084 | 0.398 | 6.519 | 9.195 | 108.8 | 377.0 | Yes |
| 1 | 200 | 0 | 0 | 0.087 | 1.049 | 8.568 | 9.560 | 104.6 | 515.5 | No |
| 1.1 | 200 | 0 | 0 | 0.088 | 1.390 | 8.159 | 9.669 | 103.4 | 488.5 | No |
| 1.2 | 200 | 0 | 0 | 0.087 | 1.212 | 8.639 | 10.143 | 98.6 | 487.2 | No |
| 1.3 | 200 | 0 | 0 | 0.089 | 1.430 | 8.857 | 10.310 | 97.0 | 577.7 | No |
| 1.4 | 200 | 0 | 0 | 0.141 | 18.582 | 9.029 | 9.904 | 101.0 | 644.3 | No |
| 1.5 | 200 | 0 | 0 | 0.156 | 5.829 | 8.852 | 9.820 | 101.8 | 618.4 | No |
| 2 | 240 | 0 | 0 | 9.609 | 20.947 | 9.223 | 10.036 | 99.6 | 754.7 | No |

## R: stream-interval 1 -> 4

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--stream-interval 4"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.083 | 0.211 | 6.588 | 9.243 | 108.2 | 410.9 | Yes |
| 1 | 200 | 0 | 0 | 0.085 | 5.805 | 7.769 | 9.840 | 101.6 | 490.6 | No |
| 1.1 | 200 | 0 | 0 | 0.083 | 0.327 | 7.082 | 9.430 | 106.0 | 448.8 | Yes |
| 1.2 | 200 | 0 | 0 | 0.093 | 3.898 | 8.610 | 10.327 | 96.8 | 531.1 | No |
| 1.3 | 200 | 0 | 0 | 0.111 | 4.056 | 8.901 | 10.269 | 97.4 | 604.0 | No |
| 1.4 | 200 | 0 | 0 | 0.151 | 10.077 | 9.011 | 10.483 | 95.4 | 615.0 | No |
| 1.5 | 200 | 0 | 0 | 1.709 | 6.664 | 9.317 | 10.322 | 96.9 | 685.8 | No |
| 2 | 240 | 0 | 0 | 8.549 | 23.131 | 9.423 | 10.566 | 94.6 | 747.1 | No |

## S: Mamba cache mode align -> all (falls back to the V1 model runner)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--mamba-cache-mode all"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.099 | 0.321 | 7.874 | 9.770 | 102.4 | 369.9 | No |
| 1 | 200 | 0 | 0 | 0.099 | 0.206 | 7.671 | 9.755 | 102.5 | 429.9 | No |
| 1.1 | 200 | 0 | 0 | 0.101 | 1.800 | 7.967 | 10.016 | 99.8 | 502.9 | No |
| 1.2 | 200 | 0 | 0 | 0.115 | 8.111 | 9.051 | 10.536 | 94.9 | 599.0 | No |
| 1.3 | 200 | 0 | 0 | 0.136 | 10.038 | 9.027 | 10.067 | 99.3 | 599.5 | No |
| 1.4 | 200 | 0 | 0 | 1.331 | 17.843 | 9.398 | 10.375 | 96.4 | 633.8 | No |
| 1.5 | 200 | 0 | 0 | 0.123 | 1.853 | 9.287 | 10.401 | 96.1 | 570.5 | No |
| 2 | 240 | 0 | 0 | 13.874 | 40.559 | 9.573 | 10.334 | 96.8 | 758.3 | No |

## T: max-num-seqs 8 -> 6

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_MAX_NUM_SEQS=6`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.118 | 27.544 | 7.151 | 12.388 | 80.7 | 407.4 | No |
| 1 | 200 | 0 | 0 | 0.953 | 27.582 | 10.765 | 12.605 | 79.3 | 473.7 | No |
| 1.1 | 200 | 0 | 0 | 10.853 | 28.835 | 11.597 | 12.633 | 79.2 | 484.0 | No |
| 1.2 | 200 | 0 | 0 | 8.879 | 27.030 | 11.527 | 12.883 | 77.6 | 477.4 | No |
| 1.3 | 200 | 0 | 0 | 29.915 | 55.137 | 11.681 | 12.914 | 77.4 | 480.6 | No |
| 1.4 | 200 | 0 | 0 | 29.190 | 61.020 | 11.833 | 13.595 | 73.6 | 457.2 | No |
| 1.5 | 200 | 0 | 0 | 35.176 | 62.659 | 11.665 | 12.850 | 77.8 | 464.4 | No |
| 2 | 240 | 0 | 0 | 57.353 | 114.345 | 11.108 | 12.179 | 82.1 | 497.2 | No |

## V: optimization-level 2 -> 3

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--optimization-level 3"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.085 | 0.181 | 6.016 | 9.102 | 109.9 | 366.3 | Yes |
| 1 | 200 | 0 | 0 | 0.091 | 1.657 | 7.717 | 9.558 | 104.6 | 498.2 | No |
| 1.1 | 200 | 0 | 0 | 0.088 | 1.170 | 7.970 | 9.653 | 103.6 | 499.2 | No |
| 1.2 | 200 | 0 | 0 | 0.089 | 1.346 | 8.429 | 9.855 | 101.5 | 544.7 | No |
| 1.3 | 200 | 0 | 0 | 0.087 | 2.488 | 8.686 | 10.239 | 97.7 | 529.4 | No |
| 1.4 | 200 | 0 | 0 | 0.765 | 13.570 | 9.041 | 10.556 | 94.7 | 674.0 | No |
| 1.5 | 200 | 0 | 0 | 0.534 | 6.116 | 9.162 | 10.360 | 96.5 | 670.4 | No |
| 2 | 240 | 0 | 0 | 9.498 | 20.317 | 9.316 | 10.233 | 97.7 | 747.6 | No |

## W: prefill chunk (max-num-batched-tokens) 8192 -> 16384

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--max-num-batched-tokens 16384"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.083 | 0.175 | 6.406 | 9.281 | 107.7 | 362.7 | Yes |
| 1 | 200 | 0 | 0 | 0.079 | 0.167 | 7.150 | 9.498 | 105.3 | 425.1 | Yes |
| 1.1 | 200 | 0 | 0 | 0.084 | 0.903 | 7.340 | 9.414 | 106.2 | 467.1 | Yes |
| 1.2 | 200 | 0 | 0 | 0.083 | 0.450 | 8.128 | 9.713 | 103.0 | 474.4 | No |
| 1.3 | 200 | 0 | 0 | 0.106 | 3.035 | 8.796 | 9.754 | 102.5 | 550.9 | No |
| 1.4 | 200 | 0 | 0 | 2.597 | 17.371 | 9.033 | 10.233 | 97.7 | 696.7 | No |
| 1.5 | 200 | 0 | 0 | 0.211 | 6.688 | 9.170 | 10.069 | 99.3 | 668.5 | No |
| 2 | 240 | 0 | 0 | 16.208 | 28.681 | 9.233 | 10.311 | 97.0 | 766.0 | No |

## X: weights BF16 -> FP8 per-channel (online quantization)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--quantization fp8_per_channel"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 200 | 0 | 0 | 0.086 | 0.441 | 4.468 | 6.738 | 148.4 | 490.6 | Yes |
| 1.2 | 200 | 0 | 0 | 0.092 | 0.735 | 5.028 | 6.971 | 143.4 | 580.1 | Yes |
| 1.5 | 200 | 0 | 0 | 0.111 | 2.246 | 5.854 | 8.348 | 119.8 | 668.9 | No |
| 1.8 | 216 | 0 | 0 | 0.693 | 9.800 | 6.307 | 7.574 | 132.0 | 911.3 | No |
| 2 | 240 | 0 | 0 | 0.283 | 4.967 | 6.589 | 8.045 | 124.3 | 934.5 | No |
| 2.2 | 264 | 0 | 0 | 2.580 | 8.539 | 6.780 | 8.226 | 121.6 | 970.2 | No |
| 2.5 | 300 | 0 | 0 | 10.423 | 18.604 | 6.883 | 8.425 | 118.7 | 999.1 | No |
| 3 | 360 | 0 | 0 | 32.861 | 59.991 | 6.917 | 7.740 | 129.2 | 1050.1 | No |

## Y: weights BF16 -> MXFP8 (online quantization)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--quantization mxfp8"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 200 | 0 | 0 | 0.090 | 0.233 | 4.497 | 6.770 | 147.7 | 459.9 | Yes |
| 1.2 | 200 | 0 | 0 | 0.092 | 0.244 | 5.242 | 6.921 | 144.5 | 579.2 | Yes |
| 1.5 | 200 | 0 | 0 | 0.096 | 0.353 | 5.840 | 7.537 | 132.7 | 641.5 | Yes |
| 1.8 | 216 | 0 | 0 | 0.133 | 1.439 | 6.168 | 8.207 | 121.9 | 825.6 | Yes |
| 2 | 240 | 0 | 0 | 0.152 | 5.606 | 6.473 | 7.840 | 127.6 | 868.8 | No |
| 2.2 | 264 | 0 | 0 | 4.282 | 8.514 | 6.509 | 7.623 | 131.2 | 981.4 | No |
| 2.5 | 300 | 0 | 0 | 11.805 | 16.915 | 6.794 | 8.126 | 123.1 | 999.6 | No |
| 3 | 360 | 0 | 0 | 17.884 | 35.513 | 6.744 | 8.012 | 124.8 | 1045.6 | No |

## Z: weights BF16 -> INT8 per-channel, weight only (online quantization)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--quantization int8_per_channel_weight_only"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 200 | 0 | 0 | 0.090 | 0.266 | 5.133 | 7.035 | 142.1 | 497.3 | Yes |
| 1.2 | 200 | 0 | 0 | 0.088 | 0.229 | 5.441 | 7.188 | 139.1 | 558.2 | Yes |
| 1.5 | 200 | 0 | 0 | 0.089 | 0.693 | 6.050 | 7.496 | 133.4 | 624.0 | Yes |
| 1.8 | 216 | 0 | 0 | 0.111 | 1.529 | 6.663 | 8.082 | 123.7 | 795.8 | Yes |
| 2 | 240 | 0 | 0 | 0.579 | 8.510 | 6.952 | 7.968 | 125.5 | 937.4 | No |
| 2.2 | 264 | 0 | 0 | 4.989 | 10.524 | 7.019 | 8.102 | 123.4 | 966.9 | No |
| 2.5 | 300 | 0 | 0 | 9.205 | 28.215 | 7.060 | 8.370 | 119.5 | 992.1 | No |
| 3 | 360 | 0 | 0 | 19.385 | 34.224 | 7.205 | 8.300 | 120.5 | 983.1 | No |

## M12: FP8 per-tensor weights AND max-num-seqs 8 -> 12

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_MAX_NUM_SEQS=12 VLLM_EXTRA_ARGS="--quantization fp8_per_tensor"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1.5 | 200 | 0 | 0 | 0.098 | 0.298 | 5.855 | 11.585 | 86.3 | 641.0 | No |
| 2 | 240 | 0 | 0 | 0.142 | 3.843 | 10.783 | 13.717 | 72.9 | 831.6 | No |
| 2.2 | 264 | 0 | 0 | 0.190 | 6.982 | 10.727 | 12.694 | 78.8 | 896.6 | No |
| 2.5 | 300 | 0 | 0 | 9.568 | 37.014 | 12.215 | 13.911 | 71.9 | 872.0 | No |
| 2.8 | 336 | 0 | 0 | 23.107 | 50.214 | 12.569 | 14.063 | 71.1 | 869.1 | No |
| 3 | 360 | 0 | 0 | 34.026 | 76.701 | 12.479 | 13.954 | 71.7 | 851.2 | No |
| 3.5 | 420 | 0 | 0 | 44.021 | 86.821 | 12.689 | 14.381 | 69.5 | 846.4 | No |

## M2: FP8 per-tensor weights, repeat of M at finer rates

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--quantization fp8_per_tensor"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1.6 | 200 | 0 | 0 | 0.113 | 0.539 | 6.404 | 7.569 | 132.1 | 765.3 | Yes |
| 1.8 | 216 | 0 | 0 | 0.116 | 1.223 | 6.588 | 7.693 | 130.0 | 755.9 | Yes |
| 1.9 | 228 | 0 | 0 | 0.164 | 4.523 | 6.550 | 7.812 | 128.0 | 830.2 | No |
| 2 | 240 | 0 | 0 | 0.414 | 5.131 | 6.869 | 7.885 | 126.8 | 952.5 | No |
| 2.1 | 252 | 0 | 0 | 2.070 | 5.843 | 6.958 | 8.100 | 123.5 | 917.0 | No |
| 2.2 | 264 | 0 | 0 | 4.952 | 16.481 | 6.874 | 7.918 | 126.3 | 978.6 | No |

## A3: none: second repeat of A (control)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `defaults`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.6 | 200 | 0 | 0 | 0.079 | 0.156 | 5.311 | 8.035 | 124.5 | 287.3 | Yes |
| 0.7 | 200 | 0 | 0 | 0.077 | 0.153 | 5.551 | 8.188 | 122.1 | 300.9 | Yes |
| 0.8 | 200 | 0 | 0 | 0.081 | 0.162 | 6.186 | 8.660 | 115.5 | 369.1 | Yes |
| 0.9 | 200 | 0 | 0 | 0.083 | 1.574 | 7.149 | 9.227 | 108.4 | 456.8 | Yes |
| 0.95 | 200 | 0 | 0 | 0.080 | 0.193 | 7.239 | 9.286 | 107.7 | 422.8 | Yes |
| 1 | 200 | 0 | 0 | 0.091 | 1.831 | 7.622 | 9.610 | 104.1 | 494.1 | No |
| 1.1 | 200 | 0 | 0 | 0.081 | 1.439 | 8.383 | 9.566 | 104.5 | 557.0 | No |
| 1.2 | 200 | 0 | 0 | 0.108 | 4.957 | 8.734 | 9.799 | 102.1 | 605.9 | No |
| 1.3 | 200 | 0 | 0 | 0.096 | 4.827 | 8.178 | 9.568 | 104.5 | 556.6 | No |
| 1.4 | 200 | 0 | 0 | 0.913 | 16.485 | 8.951 | 9.891 | 101.1 | 664.9 | No |

## AA: Mamba SSM state cache float32 -> bfloat16

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--mamba-ssm-cache-dtype bfloat16"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.092 | 0.306 | 6.206 | 9.328 | 107.2 | 379.2 | Yes |
| 1 | 200 | 0 | 0 | 0.094 | 0.241 | 7.655 | 9.622 | 103.9 | 451.7 | No |
| 1.1 | 200 | 0 | 0 | 0.109 | 2.745 | 7.681 | 9.885 | 101.2 | 438.6 | No |
| 1.2 | 200 | 0 | 0 | 0.142 | 6.849 | 8.388 | 10.474 | 95.5 | 565.1 | No |
| 1.3 | 200 | 0 | 0 | 0.114 | 1.436 | 8.683 | 10.168 | 98.3 | 543.4 | No |
| 1.4 | 200 | 0 | 0 | 3.916 | 14.362 | 9.210 | 11.141 | 89.8 | 703.5 | No |
| 1.5 | 200 | 0 | 0 | 0.175 | 5.095 | 9.083 | 10.333 | 96.8 | 629.7 | No |
| 2 | 240 | 0 | 0 | 8.026 | 16.324 | 9.410 | 10.273 | 97.3 | 719.3 | No |

## AB: async scheduling on -> off (switches off a default; diagnostic only)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--no-async-scheduling"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.089 | 0.436 | 10.170 | 12.229 | 81.8 | 363.0 | No |
| 1 | 200 | 0 | 0 | 0.106 | 1.905 | 11.149 | 12.228 | 81.8 | 478.2 | No |
| 1.1 | 200 | 0 | 0 | 0.088 | 8.503 | 10.735 | 12.129 | 82.4 | 440.2 | No |
| 1.2 | 200 | 0 | 0 | 0.146 | 6.109 | 11.265 | 12.855 | 77.8 | 459.9 | No |
| 1.3 | 200 | 0 | 0 | 1.775 | 14.661 | 11.425 | 13.077 | 76.5 | 552.8 | No |
| 1.4 | 200 | 0 | 0 | 4.946 | 22.456 | 11.587 | 13.467 | 74.3 | 555.8 | No |
| 1.5 | 200 | 0 | 0 | 6.911 | 21.433 | 11.772 | 12.902 | 77.5 | 570.5 | No |
| 2 | 240 | 0 | 0 | 16.944 | 61.079 | 11.808 | 12.829 | 77.9 | 596.6 | No |

## U: GPU memory utilization 0.90 -> 0.95

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--gpu-memory-utilization 0.95"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.8 | 200 | 0 | 0 | 0.091 | 0.211 | 6.234 | 8.933 | 111.9 | 342.5 | Yes |
| 1 | 200 | 0 | 0 | 0.086 | 0.218 | 7.595 | 9.340 | 107.1 | 454.4 | Yes |
| 1.1 | 200 | 0 | 0 | 0.090 | 2.564 | 7.953 | 9.938 | 100.6 | 486.4 | No |
| 1.2 | 200 | 0 | 0 | 0.089 | 3.089 | 8.376 | 9.605 | 104.1 | 510.7 | No |
| 1.3 | 200 | 0 | 0 | 0.110 | 2.169 | 8.741 | 9.990 | 100.1 | 571.6 | No |
| 1.4 | 200 | 0 | 0 | 0.147 | 10.985 | 8.989 | 10.304 | 97.1 | 635.9 | No |
| 1.5 | 200 | 0 | 0 | 0.337 | 5.916 | 9.042 | 9.857 | 101.5 | 639.1 | No |
| 2 | 240 | 0 | 0 | 5.026 | 28.016 | 9.267 | 10.148 | 98.5 | 797.4 | No |

## RR4: 4 replicas of A (one per GPU) behind round-robin dispatch

Engine: vLLM 0.30.0. GPUs: 4. Launch settings: `four start_vllm.sh servers; BENCHMARK_URL lists all four`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 3.2 | 384 | 0 | 0 | 0.085 | 0.171 | 6.128 | 8.791 | 113.8 | 373.6 | Yes |
| 4 | 480 | 0 | 0 | 0.085 | 0.207 | 7.151 | 9.242 | 108.2 | 446.0 | Yes |
| 4.4 | 528 | 0 | 0 | 0.085 | 0.170 | 8.007 | 9.322 | 107.3 | 491.0 | Yes |
| 4.8 | 576 | 0 | 0 | 0.086 | 0.623 | 8.449 | 9.623 | 103.9 | 509.2 | No |
| 5.2 | 624 | 0 | 0 | 0.103 | 4.199 | 8.880 | 9.797 | 102.1 | 608.0 | No |
| 5.6 | 672 | 0 | 0 | 0.109 | 3.212 | 8.978 | 9.828 | 101.8 | 587.5 | No |
| 6.4 | 768 | 0 | 0 | 0.616 | 7.917 | 9.233 | 10.259 | 97.5 | 645.6 | No |

## B2: SGLang with the radix (prefix) cache off, which re-enables its overlap schedule (one change from B, two from A; diagnostic) (stopped early at user request)

Engine: SGLang 0.5.10.post1. GPUs: 1. Launch settings: `SGLANG_EXTRA_ARGS="--disable-radix-cache"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.4 | 200 | 0 | 0 | 0.101 | 0.525 | 6.611 | 9.947 | 100.5 | 202.9 | No |
| 0.6 | 200 | 0 | 0 | 0.101 | 0.495 | 7.683 | 10.795 | 92.6 | 274.8 | No |
| 0.8 | 200 | 0 | 0 | 0.109 | 0.515 | 9.224 | 12.332 | 81.1 | 333.9 | No |
| 1 | 200 | 0 | 0 | 0.134 | 2.425 | 10.716 | 15.015 | 66.6 | 439.9 | No |

## Y2: MXFP8 weights, repeat of Y at finer rates

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `VLLM_EXTRA_ARGS="--quantization mxfp8"`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1.6 | 200 | 0 | 0 | 0.091 | 0.357 | 5.578 | 7.621 | 131.2 | 672.6 | Yes |
| 1.7 | 204 | 0 | 0 | 0.106 | 1.235 | 6.039 | 7.269 | 137.6 | 736.8 | Yes |
| 1.8 | 216 | 0 | 0 | 0.102 | 0.936 | 6.058 | 7.823 | 127.8 | 802.7 | Yes |
| 1.9 | 228 | 0 | 0 | 0.139 | 3.272 | 6.134 | 7.942 | 125.9 | 806.7 | No |
| 2 | 240 | 0 | 0 | 3.355 | 7.981 | 6.363 | 7.832 | 127.7 | 916.9 | No |
| 2.1 | 252 | 0 | 0 | 8.854 | 19.596 | 6.597 | 8.144 | 122.8 | 1064.6 | No |

## E4: tensor parallel 1 -> 4 (4 GPUs) (stopped early at user request)

Engine: vLLM 0.30.0. GPUs: 4. Launch settings: `VLLM_TP=4 VLLM_GPU_ID=4,5,6,7`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 200 | 0 | 0 | 0.092 | 0.237 | 2.885 | 4.024 | 248.5 | 118.1 | Yes |
| 1.5 | 200 | 0 | 0 | 0.090 | 0.189 | 3.432 | 5.389 | 185.6 | 185.2 | Yes |
| 2 | 240 | 0 | 0 | 0.112 | 0.671 | 3.918 | 5.640 | 177.3 | 260.2 | Yes |
| 2.5 | 300 | 0 | 0 | 0.116 | 0.733 | 4.318 | 6.721 | 148.8 | 273.7 | Yes |
| 3 | 360 | 0 | 0 | 0.215 | 2.880 | 4.537 | 5.984 | 167.1 | 332.3 | No |

## A4: none: baseline control with 600 requests per rate (3x the starter minimum) (stopped early at user request)

Engine: vLLM 0.30.0. GPUs: 1. Launch settings: `defaults`.

| Offered rate (req/s) | Completed | Failed | Timed out | p50 TTFT (s) | p95 TTFT (s) | p50 TPOT (ms) | p95 TPOT (ms) | p95 speed (tokens/s/user) | Throughput (tokens/s/GPU) | Meets SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.9 | 600 | 0 | 0 | 0.083 | 0.337 | 7.353 | 9.477 | 105.5 | 449.0 | Yes |
