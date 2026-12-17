# DeepSeek-V4-Flash-0731 on 8×H20 (96GB): Single TP8 vs. PD Disaggregation (4P+4D) Benchmark

End-to-end serving benchmark comparing **Single-Service TP8** vs. **Prefill-Decode (PD) Disaggregation (4P+4D with Mooncake Intra-Node NVLink + `sgl-router`)** for **`DeepSeek-V4-Flash-0731`** on a single **8 × NVIDIA H20 (95.6 GiB, NV18 NVSwitch)** node running **SGLang 1.0.0**.

> **Interactive Report:** [View Live Benchmark Report (GitHub Pages)](https://quicksandznzn.github.io/deepseek-v4-flash-h20-pd-benchmark/) — or open [`index.html`](./index.html) directly in any browser (zero external CDN dependencies).

---

## References & Acknowledgements

This implementation and benchmark report were directly inspired by and adapted from the engineering work by the Ant International AI Infra Team and LMSYS:

- **Ant International AI Infra Team & LMSYS Org** — [*Optimizing DeepSeek-V4.1-Flash PD & Colocate Serving on H20-3e*](https://www.lmsys.org/blog/2026-11-19-deepseek-v41-h20) (November 19, 2026)
- **[SGLang](https://github.com/sgl-project/sglang)** (`v1.0.0`, `sglang.benchmark.serving`, `sgl-router`) & **[Mooncake](https://github.com/kvcache-ai/Mooncake)** Transfer Engine

**What we adopted from the LMSYS post:**
- Core intra-node PD parallelism topology: **4P Prefill with Context Parallel (`--enable-prefill-cp --cp-strategy interleave`)** + **4D Decode with Attention Data Parallel (`--attn-dp-size 4 --enable-dp-lm-head`)** + **Tensor-Parallel MoE (`--ep-size 1`)** + **Mooncake `INTRA_NODE_NVLINK`**.
- Clean technical-blog presentation style for the interactive HTML report (`index.html`).

**What this repository adds & how it differs:**
- Evaluates **`DeepSeek-V4-Flash-0731`** on **96 GB H20** (rather than 141 GB H20-3e; note that on 96 GB H20, `DeepSeek-V4.1-Flash-1017` requires ~90–91 GiB/GPU for weights alone at TP4 and therefore cannot run single-node 4P+4D, whereas `DeepSeek-V4-Flash-0731` runs 4P+4D cleanly up to 250K context and `c=32`).
- Sweeps the full **`512 → 250K` × `c=1/3/6/12`** crossover matrix (35 baseline cases, 100% pass, identical seeds & SGLang image digest).
- Measures **open-loop Poisson mixed workloads (`1 / 4 / 8 RPS`)** without client-side concurrency caps to isolate long-request interference on short (`<8K`) requests.
- Includes a **19-case high-concurrency tuned PD pass** (`--max-running-requests 32`, `--max-prefill-tokens 16384`, `SYS_NICE` NUMA pinning) up to `c=32`.

---

## Key Findings

All **35/35 baseline cases** (Single TP8 & PD 4P+4D) and **19/19 high-concurrency tuned PD cases** completed with **0 failures** (including `250K` context at `c=6` and `c=32` stress tests).

| Workload | Single TP8 (`c=12`) | PD Baseline (`8K / c=12`) | PD Tuned (`16K / c=32`) | Takeaway |
| --- | ---: | ---: | ---: | --- |
| **Short (`512 → 128`)** | `683.7 tok/s` (TPOT `13.0 ms`) | `658.5 tok/s` (`8.52 ms`) | `1,371.8 tok/s` @ `c=32` (`13.4 ms`) | TP8 wins at `c ≤ 6`; Tuned PD reaches 2.0× ceiling at `c=32` |
| **Regular (`4K → 512`)** | `851.1 tok/s` (TPOT `9.84 ms`) | `1,013.4 tok/s` (`6.65 ms`) | `1,370.3 tok/s` @ `c=32` (`8.86 ms`) | Crossover at `c=12` (`+19.1%`); `+61%` at `c=32` |
| **Long (`32K → 512`)** | `175.5 tok/s` (TPOT `45.7 ms`) | `180.6 tok/s` (`3.05 ms`) | `193.7 tok/s` @ `c=12` (`3.01 ms`) | TPOT **-93.4%**, ITL P99 `842 → 16.6 ms` |
| **Long (`64K → 512`)** | `83.6 tok/s` (TPOT `84.7 ms`) | `89.3 tok/s` (`3.09 ms`) | `95.6 tok/s` @ `c=12` (`3.19 ms`) | Throughput **+14.4%**, TPOT **-96.2%**, E2E P99 `-57%` |
| **Long (`128K → 512`)** | `35.5 tok/s` (TPOT `255.5 ms`) | `42.5 tok/s` (`9.81 ms`) | `45.4 tok/s` @ `c=12` (`9.83 ms`) | Throughput **+27.9%**, TPOT **-96.2%**, ITL P99 `6729 → 20 ms` |
| **Extreme (`250K → 512`, `c=6`)** | `15.0 tok/s` (TPOT `269.1 ms`) | `20.8 tok/s` (`7.67 ms`) | — | Throughput **+38.5%**, TPOT **-97.1%**, E2E P99 `-59%` |
| **Decode-Heavy (`1K → 2K`)** | `1,801.4 tok/s` (TPOT `4.44 ms`) | `1,462.5 tok/s` (`5.14 ms`) | `2,516.3 tok/s` @ `c=32` (`8.03 ms`) | TP8 wins at `c ≤ 12`; Tuned PD reaches **+39.7%** at `c=32` |
| **Shared Prefix (`28K+4K → 512`)** | `780.7 tok/s` (hit `81.9%`) | `968.0 tok/s` (hit `81.9%`) | `1,158.7 tok/s` @ `c=32` (`3.87 ms`) | `75.8K` input tok/s, `83.9%` RadixCache hit rate |
| **Mixed Open-Loop (`1 RPS`)** | `282.6 tok/s` (TPOT `30.1 ms`) | `299.9 tok/s` (`3.77 ms`) | — | Short `<8K` requests: TTFT `-31.9%`, TPOT **`-88.2%`**, E2E **`-60.0%`** |
| **Mixed Open-Loop (`4 RPS`)** | `357.9 tok/s` (TPOT `26.3 ms`) | `421.3 tok/s` (`4.15 ms`) | `449.5 tok/s` (`4.22 ms`) | Throughput **`+25.6%`**, E2E P50 **`-40.7%`**, GPU balance **4P 85% / 4D 80%** |

---

## Environment

- **Hardware:** 8 × NVIDIA H20 (95.6 GiB HBM3 each, 500W TDP, full **NV18 NVSwitch** mesh; GPU 0–3 on NUMA 0, GPU 4–7 on NUMA 1)
- **Software:** NVIDIA Driver `535.216.01`, SGLang `1.0.0` (`lmsysorg/sglang:latest`, digest `sha256:e21b633654406e021e6c9af832ccd5a6b2b07ea083f2b1b1e11c3a59ccbf1b4d`), PyTorch `2.14` / CUDA `13.0`
- **Model:** `DeepSeek-V4-Flash-0731` (262,144 context length, Marlin MoE, DSPARK speculative decoding)
- **Benchmark Engine:** `python3 -m sglang.benchmark.serving` (`--output-details`, deterministic per-case `--seed`, `--flush-cache` before every case)

---

## Repository Structure

```text
.
├── index.html                                # Self-contained interactive HTML report (LMSYS style)
├── README.md
├── deploy/
│   ├── docker-compose-single-tp8.yaml        # Baseline 8-GPU TP8 single service
│   ├── docker-compose-pd-bench.yaml          # Tuned 4P+4D PD benchmark deployment (c=32, 16K prefill)
│   └── docker-compose-pd-prod.yaml           # Production mixed-workload PD deployment (overload guard + restart + log rotation)
├── scripts/
│   └── bench.py                              # Orchestrator wrapping sglang.benchmark.serving + nvidia-smi + /metrics capture
└── data/                                     # Sanitized raw benchmark artifacts (generated_texts stripped)
    ├── single-tp8-full/                      # 35 baseline cases on Single TP8
    ├── pd-4p4d-full/                         # 35 baseline cases on PD 4P+4D (8K prefill / c=12)
    └── pd-4p4d-high-conc/                    # 19 tuned cases on PD 4P+4D (16K prefill / c=32, incl. c=24/32 & 8 RPS)
```

Each folder under `data/` contains:
- `summary.csv` — aggregated throughput and latency percentiles per case
- `manifest.json` — container images, exact CLI arguments, and per-case seeds
- `gpu.csv` — per-GPU utilization, memory, power, and temperature sampled every 2 seconds
- `results/*.jsonl` — per-request numeric arrays (`input_lens`, `output_lens`, `ttfts`, `itls`, `latencies`, `errors`, `accept_length`; `generated_texts` omitted for cleanliness)
- `metrics/*.prom` — before/after Prometheus `/metrics` snapshots (`server` in single mode; `prefill` & `decode` in PD mode)
- `logs/*.log` — raw `sglang.benchmark.serving` stdout/stderr logs

---

## Reproduction

Set `MODELS_DIR` (and optionally `HF_CACHE_DIR`) to your local model cache directory containing `hub/models/deepseek-ai/DeepSeek-V4-Flash-0731`:

```bash
export MODELS_DIR=/path/to/models
export HF_CACHE_DIR=/path/to/huggingface
docker pull lmsysorg/sglang:latest
```

### 1. Single-Service TP8 Baseline (35 cases)

```bash
docker compose -f deploy/docker-compose-single-tp8.yaml up -d --pull never
# Wait until http://127.0.0.1:8501/health returns 200 OK
nohup bash -c './scripts/bench.py single --smoke && ./scripts/bench.py single' > bench-single.log 2>&1 &
```

### 2. PD Disaggregation (4P+4D) — Full Matrix & High-Concurrency Pass

Stop the single service first so all 8 GPUs and port `8501` are released:

```bash
docker compose -f deploy/docker-compose-single-tp8.yaml down
docker compose -f deploy/docker-compose-pd-bench.yaml up -d --pull never
# Compose waits until prefill (9091) and decode (9092) are healthy before starting sgl-router (8501)

# Full 35-case matrix:
nohup bash -c './scripts/bench.py pd --smoke && ./scripts/bench.py pd --profile full' > bench-pd-full.log 2>&1 &

# High-concurrency 19-case headroom suite (c=12 anchors + c=24/32 & 8 RPS):
nohup bash -c './scripts/bench.py pd --smoke && ./scripts/bench.py pd --profile high-conc' > bench-pd-high-conc.log 2>&1 &
```

### 3. Production Mixed-Workload PD Deployment

```bash
docker compose -f deploy/docker-compose-pd-prod.yaml up -d --pull never
```

Configurable environment variables in `deploy/docker-compose-pd-prod.yaml`:
- `PREFILL_MAX_RUNNING_REQUESTS` (default `24`)
- `DECODE_MAX_RUNNING_REQUESTS` (default `32`)
- `ROUTER_MAX_INFLIGHT` (default `64`, paired with `--filter overloaded`)
- `ROUTER_REQUEST_TIMEOUT_SECS` (default `600`)
