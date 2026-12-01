# Serving lab: concurrency and batching

This lab connects the real local vLLM server to Day 1 interview questions Q1
and Q2. It builds on the previous [real-model results](REAL_MODEL_RESULTS.md)
but measures requests through an HTTP API instead of calling the model directly.

## What we have set up

The server runs in WSL using a separate `~/vllm-lab` virtual environment, with
Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`,
FP16, an 8,192-token context limit, 0.75 GPU-memory utilization, and prefix
caching enabled. It listens at `127.0.0.1:8000` **inside WSL**. Keep the server
terminal open; this client does not start, configure, or stop the server.

The client uses only Python's standard library. Run it from WSL so its
`127.0.0.1` refers to the same network namespace as the server. It sends only
the public, locally defined example prompts to that local server.

The server was verified with `/health`, `/v1/models`, one ordinary response,
and one streamed response. Those checks establish basic operation, not
production readiness or model accuracy.

## Our question and prediction

**Question:** What changes when multiple users send requests at once?

Predict before running:

1. Will output tokens per second increase when concurrency rises from 1 to 4?
2. Will a single request's time to first text and end-to-end time increase?
3. Will the server show multiple running requests and any waiting requests?
4. At which level will the gain flatten, if at all?

Concurrency is the maximum number of client requests in flight, **not** a
command to the server to use a fixed batch size. vLLM's scheduler determines
which requests run together and can change that grouping during generation.
Multiple running requests are evidence of overlap, not by themselves a direct
record of the exact batch on every engine step.

## Run

Confirm the server is still running in its own terminal:

```bash
curl --fail -sS -w '\nHTTP status: %{http_code}\n' http://127.0.0.1:8000/health
```

In another WSL terminal, run:

```bash
cd "/mnt/d/Projects/Python/Inference Engineering/gpu_practice_days1-3/gpu_practice"
source ~/vllm-lab/bin/activate
python serving_concurrency_lab.py --output results/serving-concurrency.json
```

The client runs one warm-up request, then the **same 16 questions** at
concurrency 1, 2, 4, and 8. At each level it submits all 16 to a worker pool;
as a request finishes, the next waiting client task is sent. This is a
**closed-loop**, finite workload, not a fixed requests-per-second arrival
process. Output is capped at 64 tokens and uses temperature 0.

The server currently has prefix caching enabled. To reduce cache reuse in this
batching experiment, each request receives a different fixed-width marker at
the beginning of its system message. The user questions remain the same.
Markers still change the full input, and their token counts may differ; they
can also affect answers. Cache hits are **not guaranteed to be zero**: inspect
the saved token counters. If hits occur, treat them as a confounding factor;
do not describe the run as prefix-cache-disabled. A separate cache-disabled
server run is needed for a strict no-cache comparison.

The script writes a new JSON file and refuses to overwrite an existing one.
For another run, pick a different filename. For a smaller smoke run:

```bash
python serving_concurrency_lab.py --concurrency 1 2 --requests 2 \
  --max-tokens 16 --output results/serving-smoke.json
```

`--help` lists the options. The client prints errors and returns a nonzero exit
status if requests or metric samples fail. Per-request errors are saved in the
report. A startup/warm-up or before/after metrics failure stops the run instead
of reporting a misleading success.

## Read the results

For each concurrency level, the JSON includes:

- `results`: the exact question, unique system marker, response, finish reason,
  prompt/output token counts, and per-request timing or error. `length` as a
  finish reason means generation reached its configured limit.
- `first_text_ms_p50` and `first_text_ms_p95`: client time from starting the
  HTTP request until the **first non-empty text event**, summarized across
  successful requests. Empty role events are ignored. This is not necessarily
  the model's first generated token: streaming may buffer tokens before text
  appears, and network/client overhead is included.
- `end_to_end_ms_p50` and `end_to_end_ms_p95`: client time from starting the
  HTTP request to receiving the stream's `[DONE]` event. Both latency measures
  exclude the time a task waits in the client's worker-pool queue before it
  starts. With only 16 observations, p95 is illustrative, not a reliable
  production tail estimate; we intentionally do not report p99.
- `completion_tokens_per_second`: total successful completion tokens reported
  by the server divided by the whole level's wall-clock duration.
  `successful_requests_per_second` uses the same denominator. Failed requests
  consume time but do not contribute tokens or successful requests. Output
  lengths differ by answer, so compare token counts and finish reasons too.
- `server_counter_deltas`: differences between server metrics immediately
  before and after the level. Prefix-cache queries and hits count **tokens**,
  not requests. Queue-time and server-TTFT `_sum` values are seconds; divide
  by their corresponding `_count` delta to get the mean when count is nonzero.
  These metrics are server-wide, so other traffic makes the comparison invalid.
- `sampled_max_gauges`: largest observed running-request count, waiting count,
  and KV usage fraction from polls approximately 100 ms apart. They are
  sampled lower bounds on the observed maxima: short spikes can be missed.
  A KV usage fraction is not total GPU memory usage.
- `vllm:iteration_tokens_total_count` and `_sum` are the number of engine
  steps and total scheduled tokens over those steps. They can provide context
  for scheduler activity but do **not** directly report batch size.

Server metrics include other requests that may arrive during the level. Run
the lab without other client traffic. Their time boundaries do not exactly
match the client wall-clock boundaries.

## What this can and cannot tell us

This small experiment can show how concurrency, throughput, latency, and
sampled scheduler activity relate for this server and workload. It cannot
prove which mechanism caused a change without additional profiling and
controlled experiments. A throughput gain does not automatically mean an
improved user experience, and a quiet sampled queue does not prove that no
request ever waited.

The questions are short and the sample is small. We do not measure p99,
open-loop arrival rates, long-context workloads, cost, autoscaling, or the
10,000-RPS architecture. Temperature 0 does not guarantee bit-identical
outputs across different batch shapes. Check the answers and compare token
counts before attributing differences to batching. GPU clocks and warm-up
can also change results; repeat runs and record server configuration.

After we understand this run, we can independently test **prefix caching**
with repeated long documents, comparing cold and warm requests and
cache-enabled versus cache-disabled server configurations.
