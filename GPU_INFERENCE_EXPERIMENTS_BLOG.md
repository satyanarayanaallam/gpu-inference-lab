# Learning LLM Inference by Measuring It

Two experiments, November 29-30, 2026

When preparing for inference-engineering interviews, it is easy to repeat
phrases like "decode is memory-bound," "use continuous batching," or "cache
the prefix." I wanted to see what those ideas mean in practice, using the
same real model on my own GPU.

These are small learning experiments, not production benchmarks. The first
calls the model directly from Python. The second runs a real inference server
and sends concurrent HTTP requests. Together they establish a baseline and
show which questions we still need to answer.

## Experiment 1: A real model answering questions about documents

**Date:** November 29, 2026

### Question

What happens to first-token latency, decode latency, GPU memory, and answer
quality as a real model answers questions with different document lengths?

### Setup

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`, revision
  `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- **GPU:** NVIDIA GeForce RTX 5060 Ti, approximately 15.93 GiB VRAM.
- **Software:** WSL, Python 3.12.3, PyTorch 2.15.0+cu132,
  Transformers 4.57.6.
- **Workload:** English document question answering from LongBench-E
  MultiFieldQA-en; batch size 1; FP16; greedy decoding; maximum 32 output
  tokens.
- **Runs:** six questions, a repeat of those same six, and a larger run of
  15 questions with five per prompt-length bucket.

The script loads the model once, then processes questions sequentially. It
counts the **formatted prompt's tokens** using Qwen's tokenizer rather than
assuming that words and tokens are the same. The larger run includes the
same six examples as the earlier runs.

### Results

The 15-question run produced the following results. TTFT and TPOT are medians
across five questions per bucket; memory is the largest peak observed in the
bucket.

| Actual prompt lengths | TTFT | TPOT | Peak PyTorch allocated GPU memory | Mean answer F1 |
|---|---:|---:|---:|---:|
| 1,696-2,020 tokens | 143 ms | 19.0 ms/token | 3.06 GiB | 0.412 |
| 2,897-3,872 tokens | 283 ms | 18.5 ms/token | 3.22 GiB | 0.564 |
| 5,004-7,031 tokens | 532 ms | 18.8 ms/token | 3.50 GiB | 0.553 |

All 15 responses reached an end-of-sequence token. Two reached it on token 32,
the configured maximum. The six-question baseline and repeat produced the same
answers; their bucket-median TTFTs were about 152/151 ms, 266/265 ms, and
542/541 ms respectively. The larger run also produced the same answers for
those six shared questions.

### What happened inside the model?

For each question, the first forward pass processes the document and question.
This is **prefill**: the model computes attention keys and values and produces
the first output token. Later forward passes generate the remaining tokens
during **decode**, reusing the keys and values in a KV cache.

The cache is temporary state for that question, not part of the model weights.
It starts empty for the next question. Even so, it is useful within an answer:
the model need not recompute the prompt's keys and values for every output
token. This experiment used the cache but **did not measure a cache-disabled
comparison**, so it cannot quantify the cache's speedup.

The longer-prompt buckets had higher TTFT and higher peak allocated memory.
The KV cache contributes to memory growth, but the memory measurement also
includes model weights and other tensors. Median TPOT stayed near 18-19
ms/token in these examples; that does not prove decode time is independent of
context length.

### What did the quality score miss?

The answer F1 is normalized word overlap with a reference, **not the
percentage of questions answered correctly**. It exposed two opposite
problems:

- A matching year with a different dash and extra wording received a low
  score of **0.154**.
- An answer with the wrong year received **0.875**, because the rest of the
  sentence matched much of the reference.

Reading the answers matters. A fluent response or a high overlap score can
still be wrong; a low overlap score can penalize a correct answer.

### Limits

Each bucket has only five examples, with different documents and questions.
We cannot attribute quality differences solely to length. The shortest
selected prompts were still around 1,700 tokens, so this run does not
represent short chat requests. Timing excludes model loading, tokenization,
networking, and request queueing. It also does not measure concurrent users.

**Takeaway:** a real-model, batch-one baseline made prefill and memory costs
visible and revealed the weakness of relying only on word-overlap scoring.
It did not test a serving scheduler or reuse the same document cache across
requests.

See the [detailed results](REAL_MODEL_RESULTS.md), the
[15-question data](results/longbench-15.json), and the
[experiment guide](REAL_MODEL_LAB.md).

## Experiment 2: Serving the model and varying concurrency

**Date:** November 30, 2026

### Question

What happens to throughput and individual-request latency when multiple
clients send requests to a real LLM server at the same time?

### Setup

I ran **vLLM 0.34.0** in a separate WSL environment on the same GPU, serving
the same model revision in FP16. The server used an 8,192-token maximum
context length, a GPU-memory-utilization setting of 0.75, and prefix caching
enabled. It listened on local WSL localhost; this was not a public deployment.

Getting the server running was itself informative: after installing vLLM and
FlashInfer kernels, startup initially failed because Triton could not find
`Python.h`. Installing the WSL Python 3.12 development headers fixed that
specific failure. The `/health` endpoint then returned HTTP 200, and
`/v1/models` showed the expected model. Both ordinary and streamed requests
worked.

The initial model answers to inference terminology were vague or used the
wrong meaning of the words. That reinforced the first experiment's quality
lesson: a working server and fluent output do not guarantee a correct answer.

### Workload and measurements

The client sends the same 16 short, varied questions at concurrency **1, 2,
4, and 8**. Each level has 16 requests, temperature 0, and a maximum of
64 output tokens. After a request finishes, the worker sends the next
question: this is a finite **closed-loop** workload, not a fixed-rate traffic
generator.

Each request gets a distinct marker early in its system message to reduce
shared-prefix reuse. The questions stay the same, but the markers change the
complete prompt and can change token counts or answers. We checked server
cache counters rather than assuming this worked.

The client records:

- **First-text latency:** time from starting the HTTP request until the first
  non-empty streamed text arrives at the client.
- **End-to-end latency:** time from starting the request until the stream's
  `[DONE]` event arrives.
- **Throughput:** successful output tokens divided by the wall time for the
  whole concurrency level.
- **Server observations:** prefix-cache token counters and sampled running,
  waiting, and KV-usage gauges.

First-text latency is **not exactly server TTFT**. The first streaming event
can be an empty role event, and text can be buffered; client and network
overhead are included. Client latencies also exclude time spent waiting in
the client's own worker pool before a request starts.

### Results

All 64 requests completed successfully. Each row represents 16 requests;
latencies are client-side.

| Concurrency | Output tokens/s | Successful requests/s | First text p50 / p95 | End-to-end p50 / p95 | Max running observed |
|---:|---:|---:|---:|---:|---:|
| 1 | 92.6 | 4.0 | 24.9 / 27.5 ms | 210 / 445 ms | 1 |
| 2 | 174.3 | 7.6 | 31.9 / 34.2 ms | 219 / 434 ms | 2 |
| 4 | 333.1 | 15.5 | 32.2 / 50.3 ms | 217 / 391 ms | 4 |
| 8 | 507.1 | 22.4 | 40.2 / 77.3 ms | 242 / 467 ms | 8 |

At concurrency 8, output throughput was about **5.5 times** the concurrency-1
result; median first-text latency increased from about **25 to 40 ms**. Total
output tokens varied across levels, from 344 to 369, and some answers differed.
These differences matter when interpreting throughput and quality.

The server recorded **zero prefix-cache hit tokens** at every level. Sampled
maximum running-request counts rose with concurrency, while the sampled
waiting-request maximum was zero. Maximum sampled KV usage rose from about
0.065% to 0.347% of the server's KV-cache capacity. These are polling
snapshots; a brief queue or higher peak could have occurred between samples.
KV-cache usage is not the same as total GPU memory usage.

### Why is this relevant to batching?

Multiple requests were in flight, and the server observed multiple running
requests. The improved aggregate throughput is consistent with the server
handling work together more efficiently. Client concurrency, however, is
**not a fixed engine batch size**: the scheduler decides which work runs at
each step. The measurements do not directly record every batch composition,
so they do not prove the exact mechanism behind the speedup.

The result illustrates a tradeoff: higher throughput can come with higher
individual latency. For an interview, the important next question is not
simply "Which setting has the highest tokens/s?" but "Which setting meets
the latency and quality requirements for this workload?"

### Limits

Sixteen observations per level are not enough for reliable production p95 or
p99 conclusions; the displayed p95s are illustrative, and this lab does not
report p99. Requests are short, the load is closed-loop, the GPU is local,
and the server may have warmed differently at successive levels. The changing
system markers and generated lengths add variation. Temperature 0 does not
guarantee identical output across batch shapes.

This run does not establish a saturation point, a 10,000-RPS architecture,
an autoscaling policy, or cost per token. We did not independently verify
whether other traffic occurred, and metrics are server-wide rather than
isolated per client.

**Takeaway:** on this workload, higher concurrency substantially increased
aggregate throughput, with a higher median first-text latency. The right
production setting still depends on tail latency, errors, workload mix,
quality, and cost.

See the [serving lab guide](SERVING_LAB.md) and
[individual request data](results/serving-concurrency.json).

## How the two experiments connect

Experiment 1 shows what happens **inside one local model invocation**:
prefill, cached decode, and memory for a single question. Experiment 2 adds
the **serving layer**: HTTP requests, streaming, a scheduler, concurrent
users, and server-wide metrics.

They are complementary, but their numbers should not be directly compared.
The first uses long document questions and direct PyTorch calls; the second
uses short prompts through vLLM. Their timing boundaries, engines, software
environments, and output lengths differ. The experiments establish a
baseline for asking better questions, not a controlled comparison between
PyTorch and vLLM.

## Next questions to test

1. **Shared-prefix caching:** ask several questions about the same long
   document. Compare cold and warm requests with prefix caching enabled and
   disabled, including the cost of the initial prefill and cache-hit counters.
2. **Long-context concurrency:** vary both context length and client
   concurrency, while tracking TTFT, decode behavior, KV pressure, and errors.
3. **Traffic growth:** introduce a fixed arrival-rate workload with enough
   requests to examine queueing and tail latency. Distinguish client-side
   latency from server-side queue and prefill metrics.
4. **Other hardware:** reproduce a clearly defined workload on Apple MPS and
   Kaggle TPU only after validating their respective execution paths and
   accounting for precision, compilation, and timing differences.

Those are future experiments, not results from the two runs above.
