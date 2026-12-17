#!/usr/bin/env python3
"""Compare DeepSeek-V4-Flash-0731 Single TP8 and PD (4P+4D) deployments using sglang.benchmark.serving."""
import argparse
import csv
import dataclasses
import hashlib
import http.client
import json
import math
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PRESETS = {
    "0731": {
        "model": "DeepSeek-V4-Flash-0731",
        "tokenizer": "/root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4-Flash-0731",
        "containers": {
            "single": ["sglang-deepseek-v4-flash-0731-server"],
            "pd": ["deepseek-v4-flash-0731-" + role for role in ("prefill", "decode", "router")],
        },
        "exec_containers": {
            "single": "sglang-deepseek-v4-flash-0731-server",
            "pd": "deepseek-v4-flash-0731-router",
        },
        "compose": {
            "single": "deploy/docker-compose-single-tp8.yaml",
            "pd": "deploy/docker-compose-pd-bench.yaml",
        },
    },
}

MODEL = PRESETS["0731"]["model"]
DEFAULT_TOKENIZER = PRESETS["0731"]["tokenizer"]
HOST = "127.0.0.1"
PORT = 8501
CONTEXT_LIMIT = 262144
ROOT = Path(__file__).resolve().parent.parent

CONTAINERS = PRESETS["0731"]["containers"]
EXEC_CONTAINERS = PRESETS["0731"]["exec_containers"]
METRICS_ENDPOINTS = {
    "single": {"server": ("127.0.0.1", 8501)},
    "pd": {"prefill": ("127.0.0.1", 9091), "decode": ("127.0.0.1", 9092)},
}
FLUSH_ENDPOINTS = {
    "single": [("127.0.0.1", 8501)],
    "pd": [("127.0.0.1", 9091), ("127.0.0.1", 9092)],
}

BENCH_MODULES = ("sglang.benchmark.serving", "sglang.bench_serving")

SUMMARY_FIELDS = [
    "case",
    "group",
    "dataset",
    "seed",
    "num_prompts",
    "max_concurrency",
    "request_rate",
    "input_len",
    "output_len",
    "shared_prefix_len",
    "range_ratio",
    "started",
    "wall_seconds",
    "status",
    "exit_code",
    "completed",
    "failed",
    "duration_s",
    "concurrency",
    "total_input_tokens",
    "total_output_tokens",
    "request_throughput",
    "input_throughput",
    "output_throughput",
    "total_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p90_ttft_ms",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p90_tpot_ms",
    "p95_tpot_ms",
    "p99_tpot_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "p90_itl_ms",
    "p95_itl_ms",
    "p99_itl_ms",
    "mean_e2e_latency_ms",
    "median_e2e_latency_ms",
    "p90_e2e_latency_ms",
    "p95_e2e_latency_ms",
    "p99_e2e_latency_ms",
    "error",
]


@dataclasses.dataclass(frozen=True)
class BenchCase:
    name: str
    group: str
    dataset: str
    num_prompts: int
    max_concurrency: Optional[int]
    request_rate: str = "inf"
    input_len: Optional[int] = None
    output_len: Optional[int] = None
    range_ratio: Optional[float] = None
    shared_prefix_len: Optional[int] = None
    gsp_question_len: Optional[int] = None
    gsp_num_groups: Optional[int] = None
    dataset_path: Optional[str] = None
    warmup_requests: int = 1
    seed: int = 0


def case_seed(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)


def make_case(**kwargs) -> BenchCase:
    kwargs.setdefault("seed", case_seed(kwargs["name"]))
    return BenchCase(**kwargs)


def scenarios(smoke: bool = False, sharegpt_path: Optional[str] = None, profile: Optional[str] = None) -> List[BenchCase]:
    selected = "smoke" if smoke else (profile or "full")
    if selected == "smoke":
        return [
            make_case(
                name="smoke-c2",
                group="smoke",
                dataset="random-ids",
                num_prompts=4,
                max_concurrency=2,
                input_len=256,
                output_len=32,
                range_ratio=1.0,
            )
        ]

    if selected == "high-conc":
        cases: List[BenchCase] = [
            # Baseline comparison anchors (same names/seeds as full profile)
            make_case(name="input-4096-c12", group="regular", dataset="random-ids", num_prompts=36, max_concurrency=12, input_len=4096, output_len=512, range_ratio=1.0),
            make_case(name="input-32768-c12", group="long", dataset="random-ids", num_prompts=36, max_concurrency=12, input_len=32768, output_len=512, range_ratio=1.0),
            make_case(name="input-65536-c12", group="long", dataset="random-ids", num_prompts=36, max_concurrency=12, input_len=65536, output_len=512, range_ratio=1.0),
            make_case(name="input-131072-c12", group="long", dataset="random-ids", num_prompts=36, max_concurrency=12, input_len=131072, output_len=512, range_ratio=1.0),
            make_case(name="decode-c12", group="decode", dataset="random-ids", num_prompts=36, max_concurrency=12, input_len=1024, output_len=2048, range_ratio=1.0),
            make_case(name="shared-c12", group="shared", dataset="generated-shared-prefix", num_prompts=36, max_concurrency=12, input_len=32768, output_len=512, shared_prefix_len=28672, gsp_question_len=4096, gsp_num_groups=1),
            make_case(name="mixed-rps4", group="mixed", dataset="random-ids", num_prompts=60, max_concurrency=None, request_rate="4", input_len=32768, output_len=1024, range_ratio=0.05),
            make_case(name="mixed-burst-c12", group="mixed", dataset="random-ids", num_prompts=60, max_concurrency=12, request_rate="inf", input_len=32768, output_len=1024, range_ratio=0.05),
            # High-concurrency headroom tests (c=24 / c=32 / 8 RPS)
            make_case(name="input-512-c24", group="short", dataset="random-ids", num_prompts=72, max_concurrency=24, input_len=512, output_len=128, range_ratio=1.0),
            make_case(name="input-512-c32", group="short", dataset="random-ids", num_prompts=96, max_concurrency=32, input_len=512, output_len=128, range_ratio=1.0),
            make_case(name="input-4096-c24", group="regular", dataset="random-ids", num_prompts=72, max_concurrency=24, input_len=4096, output_len=512, range_ratio=1.0),
            make_case(name="input-4096-c32", group="regular", dataset="random-ids", num_prompts=96, max_concurrency=32, input_len=4096, output_len=512, range_ratio=1.0),
            make_case(name="decode-c24", group="decode", dataset="random-ids", num_prompts=48, max_concurrency=24, input_len=1024, output_len=2048, range_ratio=1.0),
            make_case(name="decode-c32", group="decode", dataset="random-ids", num_prompts=64, max_concurrency=32, input_len=1024, output_len=2048, range_ratio=1.0),
            make_case(name="shared-c24", group="shared", dataset="generated-shared-prefix", num_prompts=48, max_concurrency=24, input_len=32768, output_len=512, shared_prefix_len=28672, gsp_question_len=4096, gsp_num_groups=1),
            make_case(name="shared-c32", group="shared", dataset="generated-shared-prefix", num_prompts=64, max_concurrency=32, input_len=32768, output_len=512, shared_prefix_len=28672, gsp_question_len=4096, gsp_num_groups=1),
            make_case(name="input-32768-c24", group="long", dataset="random-ids", num_prompts=48, max_concurrency=24, input_len=32768, output_len=512, range_ratio=1.0),
            make_case(name="mixed-burst-c24", group="mixed", dataset="random-ids", num_prompts=72, max_concurrency=24, request_rate="inf", input_len=32768, output_len=1024, range_ratio=0.05),
            make_case(name="mixed-rps8", group="mixed", dataset="random-ids", num_prompts=80, max_concurrency=None, request_rate="8", input_len=32768, output_len=1024, range_ratio=0.05),
        ]
        if sharegpt_path:
            for c in (12, 24, 32):
                cases.append(make_case(
                    name=f"sharegpt-c{c}",
                    group="sharegpt",
                    dataset="sharegpt",
                    num_prompts=max(36, 2 * c),
                    max_concurrency=c,
                    dataset_path=sharegpt_path,
                ))
        return cases

    cases: List[BenchCase] = []

    # 1. Short & regular fixed-length scaling
    for c in (1, 3, 6, 12):
        cases.append(make_case(
            name=f"input-512-c{c}",
            group="short",
            dataset="random-ids",
            num_prompts=36,
            max_concurrency=c,
            input_len=512,
            output_len=128,
            range_ratio=1.0,
        ))
    for c in (1, 3, 6, 12):
        cases.append(make_case(
            name=f"input-4096-c{c}",
            group="regular",
            dataset="random-ids",
            num_prompts=max(12, 3 * c),
            max_concurrency=c,
            input_len=4096,
            output_len=512,
            range_ratio=1.0,
        ))

    # 2. Long context scaling (32K, 64K, 128K)
    for length in (32768, 65536, 131072):
        for c in (1, 3, 6, 12):
            cases.append(make_case(
                name=f"input-{length}-c{c}",
                group="long",
                dataset="random-ids",
                num_prompts=max(6, 3 * c),
                max_concurrency=c,
                input_len=length,
                output_len=512,
                range_ratio=1.0,
            ))

    # 3. Decode-heavy & prefill-heavy
    for c in (1, 6, 12):
        cases.append(make_case(
            name=f"decode-c{c}",
            group="decode",
            dataset="random-ids",
            num_prompts=max(6, 3 * c),
            max_concurrency=c,
            input_len=1024,
            output_len=2048,
            range_ratio=1.0,
        ))
        cases.append(make_case(
            name=f"prefill-c{c}",
            group="prefill",
            dataset="random-ids",
            num_prompts=max(6, 3 * c),
            max_concurrency=c,
            input_len=32768,
            output_len=32,
            range_ratio=1.0,
        ))

    # 4. Shared prefix cache (official generated-shared-prefix dataset: 28K shared + 4K unique -> 512)
    for c in (1, 6, 12):
        cases.append(make_case(
            name=f"shared-c{c}",
            group="shared",
            dataset="generated-shared-prefix",
            num_prompts=max(6, 3 * c),
            max_concurrency=c,
            input_len=32768,
            output_len=512,
            shared_prefix_len=28672,
            gsp_question_len=4096,
            gsp_num_groups=1,
        ))

    # 5. Mixed lengths under open-loop Poisson RPS (1, 4) and closed-loop burst (c=12)
    for rate in ("1", "4"):
        cases.append(make_case(
            name=f"mixed-rps{rate}",
            group="mixed",
            dataset="random-ids",
            num_prompts=60,
            max_concurrency=None,
            request_rate=rate,
            input_len=32768,
            output_len=1024,
            range_ratio=0.05,
        ))
    cases.append(make_case(
        name="mixed-burst-c12",
        group="mixed",
        dataset="random-ids",
        num_prompts=60,
        max_concurrency=12,
        request_rate="inf",
        input_len=32768,
        output_len=1024,
        range_ratio=0.05,
    ))

    # 6. Optional real-text ShareGPT workload (important for realistic DSPARK speculative acceptance)
    if sharegpt_path:
        for c in (1, 6, 12):
            cases.append(make_case(
                name=f"sharegpt-c{c}",
                group="sharegpt",
                dataset="sharegpt",
                num_prompts=36,
                max_concurrency=c,
                dataset_path=sharegpt_path,
            ))

    # 7. Near context limit (250K) placed last so an OOM cannot block earlier scenarios
    for c in (1, 3, 6):
        cases.append(make_case(
            name=f"input-250000-c{c}",
            group="extreme",
            dataset="random-ids",
            num_prompts=3 * c,
            max_concurrency=c,
            input_len=250000,
            output_len=512,
            range_ratio=1.0,
        ))

    return cases


def detect_bench_entrypoint(exec_container: str) -> List[str]:
    probe = (
        "import importlib.util, sys\n"
        f"for m in {BENCH_MODULES!r}:\n"
        "    try:\n"
        "        spec = importlib.util.find_spec(m)\n"
        "    except ModuleNotFoundError:\n"
        "        spec = None\n"
        "    if spec is not None:\n"
        "        print(m)\n"
        "        sys.exit(0)\n"
        "sys.exit(1)\n"
    )
    proc = subprocess.run(
        ["docker", "exec", exec_container, "python3", "-c", probe],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return ["python3", "-m", proc.stdout.strip().splitlines()[-1]]

    cli = subprocess.run(
        ["docker", "exec", exec_container, "sglang", "bench", "serving", "--help"],
        capture_output=True, text=True, check=False,
    )
    if cli.returncode == 0:
        return ["sglang", "bench", "serving"]

    detail = (cli.stderr or proc.stderr or proc.stdout).strip()
    raise SystemExit(
        f"No SGLang serving benchmark entrypoint found in {exec_container} "
        f"(tried {', '.join(BENCH_MODULES)} and `sglang bench serving`): {detail}"
    )


def build_bench_command(
    case: BenchCase,
    exec_container: str,
    bench_entrypoint: List[str],
    model: str,
    tokenizer: str,
    host: str,
    port: int,
    container_output_file: str,
) -> List[str]:
    cmd = [
        "docker", "exec", exec_container,
        *bench_entrypoint,
        "--backend", "sglang",
        "--host", host,
        "--port", str(port),
        "--model", model,
        "--tokenizer", tokenizer,
        "--dataset-name", case.dataset,
        "--num-prompts", str(case.num_prompts),
        "--request-rate", case.request_rate,
        "--warmup-requests", str(case.warmup_requests),
        "--seed", str(case.seed),
        "--flush-cache",
        "--output-file", container_output_file,
        "--output-details",
    ]
    if case.max_concurrency is not None:
        cmd += ["--max-concurrency", str(case.max_concurrency)]
    if case.dataset == "random-ids":
        cmd += [
            "--tokenize-prompt",
            "--random-input-len", str(case.input_len),
            "--random-output-len", str(case.output_len),
            "--random-range-ratio", str(case.range_ratio),
        ]
    elif case.dataset == "generated-shared-prefix":
        groups = case.gsp_num_groups or 1
        cmd += [
            "--gsp-num-groups", str(groups),
            "--gsp-prompts-per-group", str(case.num_prompts // groups),
            "--gsp-system-prompt-len", str(case.shared_prefix_len),
            "--gsp-question-len", str(case.gsp_question_len),
            "--gsp-output-len", str(case.output_len),
        ]
    elif case.dataset == "sharegpt":
        if not case.dataset_path:
            raise ValueError("sharegpt case requires dataset_path")
        cmd += ["--dataset-path", case.dataset_path]
    else:
        raise ValueError(f"Unsupported dataset: {case.dataset}")
    return cmd


def percentile(values: List[float], p: int) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * p / 100) - 1))
    return ordered[idx]


def extract_detail_percentiles(record: Dict) -> Dict[str, Optional[float]]:
    """Compute P90/P95 in ms from sglang.bench_serving --output-details arrays when available."""
    errors = record.get("errors")

    def ok_index(i: int) -> bool:
        if not isinstance(errors, list) or i >= len(errors):
            return True
        return not errors[i]

    ttfts = record.get("ttfts")
    ttft_ms: List[float] = []
    if isinstance(ttfts, list):
        ttft_ms = [float(v) * 1000.0 for i, v in enumerate(ttfts) if ok_index(i) and v is not None]

    latencies = record.get("latencies")
    if not isinstance(latencies, list):
        latencies = record.get("e2e_latencies")
    itls = record.get("itls")

    e2e_ms: List[float] = []
    if isinstance(latencies, list):
        e2e_ms = [float(v) * 1000.0 for i, v in enumerate(latencies) if ok_index(i) and v is not None]
    elif isinstance(ttfts, list) and isinstance(itls, list):
        for i, (ttft, item) in enumerate(zip(ttfts, itls)):
            if not ok_index(i) or ttft is None or not isinstance(item, list):
                continue
            e2e_ms.append((float(ttft) + sum(float(x) for x in item if x is not None)) * 1000.0)

    itl_ms: List[float] = []
    if isinstance(itls, list):
        for i, item in enumerate(itls):
            if not ok_index(i):
                continue
            if isinstance(item, list):
                itl_ms.extend(float(x) * 1000.0 for x in item if x is not None)
            elif item is not None:
                itl_ms.append(float(item) * 1000.0)

    tpot_ms: List[float] = []
    output_lens = record.get("output_lens")
    if isinstance(latencies, list) and isinstance(ttfts, list) and isinstance(output_lens, list):
        for i, (lat, ttft, out_len) in enumerate(zip(latencies, ttfts, output_lens)):
            if not ok_index(i) or lat is None or ttft is None or not out_len or out_len <= 1:
                continue
            tpot_ms.append(max(0.0, float(lat) - float(ttft)) * 1000.0 / (out_len - 1))
    elif isinstance(itls, list) and isinstance(output_lens, list):
        for i, (item, out_len) in enumerate(zip(itls, output_lens)):
            if not ok_index(i) or not isinstance(item, list) or not out_len or out_len <= 1:
                continue
            tpot_ms.append(sum(float(x) for x in item if x is not None) * 1000.0 / (out_len - 1))

    return {
        "p90_ttft_ms": percentile(ttft_ms, 90),
        "p95_ttft_ms": percentile(ttft_ms, 95),
        "p90_tpot_ms": percentile(tpot_ms, 90),
        "p95_tpot_ms": percentile(tpot_ms, 95),
        "p90_itl_ms": percentile(itl_ms, 90),
        "p95_itl_ms": percentile(itl_ms, 95),
        "p90_e2e_latency_ms": percentile(e2e_ms, 90),
        "p95_e2e_latency_ms": percentile(e2e_ms, 95),
    }


def parse_bench_record(case: BenchCase, record: Dict, started: float, wall_seconds: float, exit_code: int) -> Dict:
    completed = record.get("completed")
    failed = (case.num_prompts - completed) if isinstance(completed, int) else None
    detail_pcts = extract_detail_percentiles(record)

    def pick(key: str):
        val = record.get(key)
        if val is not None:
            return val
        return detail_pcts.get(key)

    errors_field = record.get("errors")
    unique_errors: List[str] = []
    if isinstance(errors_field, list):
        for e in errors_field:
            if e and e not in unique_errors:
                unique_errors.append(str(e))

    status = "ok"
    if exit_code != 0:
        status = "failed"
    elif not isinstance(completed, int) or completed == 0:
        status = "failed"
    elif completed < case.num_prompts:
        status = "partial"

    return {
        "case": case.name,
        "group": case.group,
        "dataset": case.dataset,
        "seed": case.seed,
        "num_prompts": case.num_prompts,
        "max_concurrency": case.max_concurrency if case.max_concurrency is not None else "unlimited",
        "request_rate": case.request_rate,
        "input_len": case.input_len,
        "output_len": case.output_len,
        "shared_prefix_len": case.shared_prefix_len,
        "range_ratio": case.range_ratio,
        "started": started,
        "wall_seconds": round(wall_seconds, 3),
        "status": status,
        "exit_code": exit_code,
        "completed": completed,
        "failed": failed,
        "duration_s": record.get("duration"),
        "concurrency": record.get("concurrency"),
        "total_input_tokens": record.get("total_input_tokens"),
        "total_output_tokens": record.get("total_output_tokens"),
        "request_throughput": record.get("request_throughput"),
        "input_throughput": record.get("input_throughput"),
        "output_throughput": record.get("output_throughput"),
        "total_throughput": record.get("total_throughput"),
        "mean_ttft_ms": pick("mean_ttft_ms"),
        "median_ttft_ms": pick("median_ttft_ms"),
        "p90_ttft_ms": pick("p90_ttft_ms"),
        "p95_ttft_ms": pick("p95_ttft_ms"),
        "p99_ttft_ms": pick("p99_ttft_ms"),
        "mean_tpot_ms": pick("mean_tpot_ms"),
        "median_tpot_ms": pick("median_tpot_ms"),
        "p90_tpot_ms": pick("p90_tpot_ms"),
        "p95_tpot_ms": pick("p95_tpot_ms"),
        "p99_tpot_ms": pick("p99_tpot_ms"),
        "mean_itl_ms": pick("mean_itl_ms"),
        "median_itl_ms": pick("median_itl_ms"),
        "p90_itl_ms": pick("p90_itl_ms"),
        "p95_itl_ms": pick("p95_itl_ms"),
        "p99_itl_ms": pick("p99_itl_ms"),
        "mean_e2e_latency_ms": pick("mean_e2e_latency_ms"),
        "median_e2e_latency_ms": pick("median_e2e_latency_ms"),
        "p90_e2e_latency_ms": pick("p90_e2e_latency_ms"),
        "p95_e2e_latency_ms": pick("p95_e2e_latency_ms"),
        "p99_e2e_latency_ms": pick("p99_e2e_latency_ms"),
        "error": "; ".join(unique_errors)[:600] if unique_errors else None,
    }


def http_request(host: str, port: int, method: str, path: str, timeout: int = 15) -> Tuple[Optional[int], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        return resp.status, resp.read()
    except (OSError, http.client.HTTPException):
        return None, b""
    finally:
        conn.close()


def flush_worker_caches(mode: str, host: str, port: int) -> Dict[str, Optional[int]]:
    endpoints = [(host, port)] if mode == "single" else FLUSH_ENDPOINTS[mode]
    statuses: Dict[str, Optional[int]] = {}
    for ep_host, ep_port in endpoints:
        status, _ = http_request(ep_host, ep_port, "POST", "/flush_cache", timeout=30)
        statuses[f"{ep_host}:{ep_port}"] = status
    return statuses


def capture_metrics(mode: str, host: str, port: int, metrics_dir: Path, label: str, phase: str) -> None:
    endpoints = {"server": (host, port)} if mode == "single" else METRICS_ENDPOINTS[mode]
    for role, (ep_host, ep_port) in endpoints.items():
        status, body = http_request(ep_host, ep_port, "GET", "/metrics", timeout=15)
        if status == 200 and body:
            (metrics_dir / f"{label}-{role}-{phase}.prom").write_bytes(body)


def inspect_containers(mode: str, container_names: Optional[List[str]] = None) -> Dict[str, Dict]:
    fmt = "{{json .State.Running}} {{.Image}} {{json .Args}}"
    info: Dict[str, Dict] = {}
    for name in (container_names or CONTAINERS[mode]):
        raw = subprocess.check_output(["docker", "inspect", "-f", fmt, name], text=True).strip()
        running, image, args = raw.split(" ", 2)
        if running != "true":
            raise SystemExit(f"{name} is not running")
        info[name] = {"image": image, "args": json.loads(args)}
    return info


def containers_alive(mode: str, container_names: Optional[List[str]] = None) -> Tuple[bool, List[str]]:
    dead: List[str] = []
    for name in (container_names or CONTAINERS[mode]):
        proc = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0 or proc.stdout.strip() != "true":
            dead.append(name)
    return not dead, dead


def deployment(
    mode: str,
    host: str,
    port: int,
    model: str = MODEL,
    container_names: Optional[List[str]] = None,
) -> Dict[str, Dict]:
    info = inspect_containers(mode, container_names) if container_names is not None else inspect_containers(mode)
    status, body = http_request(host, port, "GET", "/v1/models", timeout=15)
    if status != 200:
        raise SystemExit(f"Expected HTTP 200 from http://{host}:{port}/v1/models, got {status}")
    models = [m["id"] for m in json.loads(body).get("data", [])]
    if model not in models:
        raise SystemExit(f"Expected {model} on http://{host}:{port}, found {models}")
    return info


def run_case(
    case: BenchCase,
    mode: str,
    exec_container: str,
    bench_entrypoint: List[str],
    tokenizer: str,
    host: str,
    port: int,
    folder: Path,
    run_id: str,
    model: str = MODEL,
    preset: str = "0731",
) -> Dict:
    logs_dir = folder / "logs"
    results_dir = folder / "results"
    metrics_dir = folder / "metrics"
    for d in (logs_dir, results_dir, metrics_dir):
        d.mkdir(exist_ok=True)

    container_out = f"/tmp/bench-{preset}-{run_id}-{case.name}.jsonl"
    host_out = results_dir / f"{case.name}.jsonl"
    log_path = logs_dir / f"{case.name}.log"

    cmd = build_bench_command(
        case=case,
        exec_container=exec_container,
        bench_entrypoint=bench_entrypoint,
        model=model,
        tokenizer=tokenizer,
        host=host,
        port=port,
        container_output_file=container_out,
    )

    conc_desc = f"c={case.max_concurrency}" if case.max_concurrency is not None else "c=unlimited"
    print(f"=== {case.name} ({case.dataset}, n={case.num_prompts}, {conc_desc}, rps={case.request_rate}) ===",
          flush=True)

    flush_worker_caches(mode, host, port)
    capture_metrics(mode, host, port, metrics_dir, case.name, "before")

    started = time.time()
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("# CMD: " + " ".join(cmd) + "\n")
        log_file.flush()
        proc = subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, check=False)
    wall = time.monotonic() - t0

    capture_metrics(mode, host, port, metrics_dir, case.name, "after")

    record: Dict = {}
    copy_err: Optional[str] = None
    try:
        cp = subprocess.run(
            ["docker", "cp", f"{exec_container}:{container_out}", str(host_out)],
            capture_output=True, text=True, check=False,
        )
        if cp.returncode == 0 and host_out.exists():
            lines = [ln for ln in host_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                record = json.loads(lines[-1])
        else:
            copy_err = (cp.stderr or cp.stdout or "missing output file").strip()
    finally:
        subprocess.run(
            ["docker", "exec", exec_container, "rm", "-f", container_out],
            capture_output=True, text=True, check=False,
        )

    row = parse_bench_record(case, record, started, wall, proc.returncode)
    if not record and copy_err and not row["error"]:
        row["error"] = f"bench_serving produced no output ({copy_err[:300]})"

    out_tps = row["output_throughput"]
    ttft = row["median_ttft_ms"]
    tpot = row["median_tpot_ms"]
    out_tps_s = f"{out_tps:.2f}" if isinstance(out_tps, (int, float)) else "n/a"
    ttft_s = f"{ttft:.1f}ms" if isinstance(ttft, (int, float)) else "n/a"
    tpot_s = f"{tpot:.2f}ms" if isinstance(tpot, (int, float)) else "n/a"
    print(
        f"  [{row['status']}] completed={row['completed']}/{case.num_prompts} "
        f"out={out_tps_s} tok/s ttft_p50={ttft_s} tpot_p50={tpot_s} ({wall:.1f}s)",
        flush=True,
    )
    if row["status"] == "failed" and log_path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        if tail:
            print("  --- log tail ---", flush=True)
            for line in tail:
                print("  " + line, flush=True)
    return row


def start_gpu_monitor(gpu_path: Path, interval: float = 2.0) -> Optional[Tuple[threading.Event, threading.Thread]]:
    if not shutil.which("nvidia-smi"):
        return None
    stop_event = threading.Event()
    query = (
        "timestamp,index,name,driver_version,"
        "utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu"
    )

    def _poll() -> None:
        header_written = False
        with gpu_path.open("w", encoding="utf-8") as out:
            while not stop_event.is_set():
                t0 = time.monotonic()
                fmt = "csv,nounits" if not header_written else "csv,noheader,nounits"
                try:
                    proc = subprocess.run(
                        ["nvidia-smi", f"--query-gpu={query}", f"--format={fmt}"],
                        capture_output=True, text=True, check=False, timeout=10,
                    )
                    if proc.returncode == 0 and proc.stdout:
                        out.write(proc.stdout)
                        out.flush()
                        header_written = True
                except (subprocess.TimeoutExpired, OSError):
                    pass
                wait = max(0.1, interval - (time.monotonic() - t0))
                stop_event.wait(wait)

    thread = threading.Thread(target=_poll, name="gpu-monitor", daemon=True)
    thread.start()
    return stop_event, thread


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=CONTAINERS, help="deployment mode to benchmark")
    parser.add_argument("--preset", choices=tuple(PRESETS), default="0731",
                        help="model deployment preset (default: 0731)")
    parser.add_argument("--smoke", action="store_true", help="short connectivity and pipeline check only")
    parser.add_argument("--profile", choices=("full", "high-conc", "smoke"), default="full",
                        help="benchmark matrix profile: full (35 cases), high-conc (19 tuned/c24-c32 cases), smoke (1 case)")
    parser.add_argument("--host", default=HOST, help=f"target host inside container (default: {HOST})")
    parser.add_argument("--port", type=int, default=PORT, help=f"target port (default: {PORT})")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer path accessible inside the exec container (defaults to preset)")
    parser.add_argument("--exec-container", default=None,
                        help="override container used for `docker exec` serving benchmark")
    parser.add_argument("--sharegpt-path", default=None,
                        help="optional ShareGPT JSON path inside the exec container for real-text DSPARK tests")
    parser.add_argument("--filter", default=None,
                        help="only run cases whose name contains this substring")
    parser.add_argument("--stop-on-error", action="store_true",
                        help="abort remaining cases on the first failed case")
    args = parser.parse_args()

    preset_cfg = PRESETS[args.preset]
    model_name = preset_cfg["model"]
    tokenizer_path = args.tokenizer or preset_cfg["tokenizer"]
    container_names = preset_cfg["containers"][args.mode]
    exec_container = args.exec_container or preset_cfg["exec_containers"][args.mode]
    profile = "smoke" if args.smoke else args.profile

    info = deployment(args.mode, args.host, args.port, model=model_name,
                      container_names=None if args.preset == "0731" else container_names)
    bench_entrypoint = detect_bench_entrypoint(exec_container)
    cases = scenarios(smoke=(profile == "smoke"), sharegpt_path=args.sharegpt_path, profile=profile)
    if args.filter:
        cases = [c for c in cases if args.filter in c.name]
        if not cases:
            raise SystemExit(f"No benchmark cases matched --filter {args.filter!r}")

    folder = Path(tempfile.mkdtemp(dir=".", prefix=time.strftime(
        f"sglang-bench-{args.preset}-{args.mode}-{profile}-%Y%m%d-%H%M%S-")))
    run_id = folder.name.rsplit("-", 1)[-1]
    print("Results:", folder, flush=True)

    manifest = {
        "preset": args.preset,
        "model": model_name,
        "mode": args.mode,
        "profile": profile,
        "host": args.host,
        "port": args.port,
        "exec_container": exec_container,
        "tokenizer": tokenizer_path,
        "engine": " ".join(bench_entrypoint),
        "containers": info,
        "cases": [dataclasses.asdict(c) for c in cases],
        "local_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy(__file__, folder)
    compose_path = ROOT / preset_cfg["compose"][args.mode]
    if compose_path.exists():
        shutil.copy(compose_path, folder)

    any_failed = False
    monitor = start_gpu_monitor(folder / "gpu.csv", interval=2.0)
    if monitor is None:
        (folder / "gpu.csv").write_text("", encoding="utf-8")
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        try:
            for case in cases:
                alive, dead = containers_alive(args.mode, container_names)
                if not alive:
                    print(f"Stopping early: container(s) not running: {', '.join(dead)}", flush=True)
                    any_failed = True
                    break
                row = run_case(
                    case=case,
                    mode=args.mode,
                    exec_container=exec_container,
                    bench_entrypoint=bench_entrypoint,
                    tokenizer=tokenizer_path,
                    host=args.host,
                    port=args.port,
                    folder=folder,
                    run_id=run_id,
                    model=model_name,
                    preset=args.preset,
                )
                writer.writerow(row)
                out.flush()
                if row["status"] != "ok":
                    any_failed = True
                    if args.stop_on_error:
                        print("Stopping early due to --stop-on-error.", flush=True)
                        break
        finally:
            if monitor is not None:
                stop_event, thread = monitor
                stop_event.set()
                thread.join(timeout=5)
            archive = shutil.make_archive(str(folder), "zip", folder.parent, folder.name)
            print("Archive:", archive, flush=True)

    return int(any_failed)


if __name__ == "__main__":
    raise SystemExit(main())
