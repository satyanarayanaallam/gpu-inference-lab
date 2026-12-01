"""Explore client concurrency against a local vLLM server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_URL = "http://127.0.0.1:8000"
PROMPTS = (
    "Name three planets in our solar system.",
    "In one sentence, explain why the sky appears blue.",
    "Give two practical ways to reduce food waste at home.",
    "What is the difference between a list and a set in Python?",
    "Summarize: A team moved its meeting to Friday because two members were traveling.",
    "Translate 'Good morning, how are you?' into Spanish.",
    "Explain what a database index does in one sentence.",
    "Write one sentence describing the water cycle.",
    "Name three things to check before going hiking.",
    "What is the difference between latency and throughput?",
    "Summarize: The library closes early on Sundays and opens at nine on weekdays.",
    "Give one advantage and one disadvantage of working remotely.",
    "What does HTTP status code 404 mean?",
    "Explain why unit tests are useful in one sentence.",
    "List three common sources of renewable energy.",
    "Describe the purpose of a budget in one sentence.",
)
GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")
COUNTERS = (
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:request_queue_time_seconds_count", "vllm:request_queue_time_seconds_sum",
    "vllm:time_to_first_token_seconds_count", "vllm:time_to_first_token_seconds_sum",
    "vllm:iteration_tokens_total_count", "vllm:iteration_tokens_total_sum",
)


def metrics(base_url, model, timeout):
    with urllib.request.urlopen(base_url + "/metrics", timeout=timeout) as response:
        lines = response.read().decode("utf-8").splitlines()
    values = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        series, value, *_ = line.split()
        name, _, labels = series.partition("{")
        if name in GAUGES + COUNTERS and f'model_name="{model}"' in labels:
            values[name] = values.get(name, 0.0) + float(value)
    missing = set(GAUGES + COUNTERS) - values.keys()
    if missing:
        raise ValueError(f"Required server metrics missing: {', '.join(sorted(missing))}")
    return values


def request_stream(base_url, model, prompt, marker, timeout, max_tokens):
    payload = {
        "model": model, "messages": [
            {"role": "system", "content": f"{marker}\nAnswer the user's question concisely."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0, "max_tokens": max_tokens, "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    start = time.perf_counter()
    first_text = None
    content = []
    usage = None
    finish_reason = None
    fingerprint = None
    done = False
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            line = line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise ValueError(f"Server stream error: {event['error']}")
            if event.get("usage") is not None:
                usage = event["usage"]
            if event.get("system_fingerprint") is not None:
                fingerprint = event["system_fingerprint"]
            for choice in event.get("choices", []):
                text = choice.get("delta", {}).get("content") or ""
                if text:
                    if first_text is None:
                        first_text = time.perf_counter()
                    content.append(text)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
    end = time.perf_counter()
    if not done or usage is None or finish_reason is None:
        raise ValueError("Incomplete stream: missing [DONE], usage, or finish reason")
    return {
        "first_text_ms": (first_text - start) * 1000 if first_text is not None else None,
        "end_to_end_ms": (end - start) * 1000,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "finish_reason": finish_reason,
        "system_fingerprint": fingerprint,
        "response": "".join(content),
    }


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def run_level(base_url, model, concurrency, prompts, run_id, timeout, max_tokens, sample_interval):
    before = metrics(base_url, model, timeout)
    snapshots = []
    sample_errors = []
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            try:
                snapshots.append(metrics(base_url, model, timeout))
            except (OSError, ValueError, urllib.error.URLError) as exc:
                sample_errors.append(f"{type(exc).__name__}: {exc}")
            stop.wait(sample_interval)

    def run_one(item):
        index, prompt = item
        marker = hashlib.sha256(f"{run_id}:{concurrency}:{index}".encode()).hexdigest()
        try:
            return {"index": index, "prompt": prompt, "system_marker": marker,
                    **request_stream(base_url, model, prompt, marker, timeout, max_tokens)}
        except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
            return {"index": index, "prompt": prompt, "system_marker": marker,
                    "error": f"{type(exc).__name__}: {exc}"}

    monitor_thread = threading.Thread(target=monitor)
    monitor_thread.start()
    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(run_one, enumerate(prompts)))
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        monitor_thread.join()
    after = metrics(base_url, model, timeout)
    deltas = {key: after[key] - before[key] for key in COUNTERS}
    if any(value < 0 for value in deltas.values()):
        raise RuntimeError("Server counters decreased during the run; server may have restarted.")
    successes = [r for r in results if "error" not in r]
    first_text = [r["first_text_ms"] for r in successes if r["first_text_ms"] is not None]
    durations = [r["end_to_end_ms"] for r in successes]
    return {
        "concurrency": concurrency, "wall_seconds": elapsed, "requests": len(results),
        "successes": len(successes), "errors": len(results) - len(successes),
        "successful_requests_per_second": len(successes) / elapsed,
        "completion_tokens_per_second": sum(r["completion_tokens"] for r in successes) / elapsed,
        "first_text_ms_p50": percentile(first_text, 0.50),
        "first_text_ms_p95": percentile(first_text, 0.95),
        "end_to_end_ms_p50": percentile(durations, 0.50),
        "end_to_end_ms_p95": percentile(durations, 0.95),
        "server_counter_deltas": deltas,
        "server_sample_count": len(snapshots),
        "sampled_max_gauges": {k: max((s[k] for s in snapshots), default=None) for k in GAUGES},
        "sampling_errors": sample_errors,
        "results": results,
    }


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New result JSON; never overwritten")
    parser.add_argument("--concurrency", type=positive_int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--requests", type=positive_int, default=16,
                        help="Number of requests per level, up to 16")
    parser.add_argument("--max-tokens", type=positive_int, default=64)
    parser.add_argument("--timeout", type=positive_int, default=120,
                        help="Per socket-operation timeout in seconds")
    args = parser.parse_args()
    if args.requests > len(PROMPTS):
        parser.error(f"--requests cannot exceed {len(PROMPTS)}")
    if len(set(args.concurrency)) != len(args.concurrency) or max(args.concurrency) > 9999:
        parser.error("concurrency levels must be unique and at most 9999")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("output must be a new file in an existing directory")

    # Distinct early system markers limit prefix reuse while keeping questions fixed.
    run_id = uuid.uuid4().hex
    print("Sending one short warm-up request.", flush=True)
    request_stream(BASE_URL, MODEL, "Say hello.", run_id, args.timeout, 8)
    levels = []
    for level in args.concurrency:
        prompts = PROMPTS[:args.requests]
        print(f"Concurrency {level}: {len(prompts)} requests", flush=True)
        level_result = run_level(BASE_URL, MODEL, level, prompts, run_id, args.timeout, args.max_tokens, 0.1)
        levels.append(level_result)
        print(f"  {level_result['successes']} succeeded, {level_result['errors']} failed; "
              f"{level_result['completion_tokens_per_second']:.1f} output tokens/s", flush=True)
    report = {
        "configuration": {"model": MODEL, "base_url": BASE_URL, "run_id": run_id,
                          "requests_per_level": args.requests, "max_tokens": args.max_tokens,
                          "timeout_seconds": args.timeout, "sampling_interval_seconds": 0.1,
                          "temperature": 0, "arrival_pattern": "closed-loop"},
        "levels": levels,
    }
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, ensure_ascii=False)
        destination.write("\n")
    print(f"Saved {args.output}", flush=True)
    if any(level["errors"] or level["sampling_errors"] or not level["server_sample_count"] for level in levels):
        print("WARNING: request or metrics sampling errors occurred; inspect the saved report.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
