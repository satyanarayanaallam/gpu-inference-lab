# Real-model baseline: results and lessons

## What we set out to learn

The existing Days 1-3 experiments use a small random-weight model and
simulations to teach concepts. This baseline adds a real instruction-tuned
model and real document-question pairs so we can observe prefill, decode,
memory, and answer quality together.

The goal is **not** to claim a production serving capacity or an official
benchmark score. We want a starting point for later experiments that change
one thing at a time.

## What ran

- **Model:** Qwen/Qwen2.5-1.5B-Instruct at revision
  `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- **Device:** NVIDIA GeForce RTX 5060 Ti; FP16; batch size 1.
- **Environment:** PyTorch 2.15.0+cu132, Transformers 4.57.6, Python 3.12.3.
- **Questions:** LongBench-E MultiFieldQA-en; greedy decoding, up to 32
  generated tokens including the end-of-sequence token.
- **Selection:** seed 42, grouping by the actual Qwen token count of the
  complete formatted prompt. No prompt is truncated to fit a bucket.
- **Runs:** [six-question baseline](results/longbench-baseline.json),
  [six-question repeat](results/longbench-repeat.json), then
  [15-question run](results/longbench-15.json).

The 15-question run contains the six earlier examples plus nine more. The six
shared examples generated identical answers in the baseline and the larger run.
This tests repeatability for those examples, not different random samples.
The [experiment guide](REAL_MODEL_LAB.md) describes the setup and timing
boundaries; [the script](real_model_longbench.py) is the implementation.

## Results: 15 questions

Each row contains **five questions**. The first two columns of time are medians
across questions; memory is the maximum peak observed in the bucket.

| Configured prompt bucket | Actual selected lengths | TTFT | TPOT | Peak allocated GPU memory | Mean answer F1 |
|---|---:|---:|---:|---:|---:|
| 1-2,048 tokens | 1,696-2,020 | 143 ms | 19.0 ms/token | 3.06 GiB | 0.412 |
| 2,049-4,096 tokens | 2,897-3,872 | 283 ms | 18.5 ms/token | 3.22 GiB | 0.564 |
| 4,097-8,192 tokens | 5,004-7,031 | 532 ms | 18.8 ms/token | 3.50 GiB | 0.553 |

All 15 responses reached an end-of-sequence token. Two did so on the 32nd
generated token, the configured limit; the saved flag indicates EOS, not that
generation was cut off before EOS.

The input set had 9, 30, and 49 candidate questions in the three buckets
respectively, plus 62 outside them. Consequently, this run does not cover
those outside examples. In particular, its "short" examples are roughly
1,700-2,000 tokens, not short chat prompts.

## What we achieved

### 1. Observed the prefill effect with a real model

**Time to first token (TTFT)** rose from a median of 143 ms in the shortest
bucket to 532 ms in the longest. Before producing an answer, the model must
process the document and question during prefill. These numbers illustrate
that cost for this specific workload and GPU.

The documents and questions differ, and there are only five in each group.
We cannot conclude that token count alone caused every difference, or use these
numbers as a general latency formula.

### 2. Established a decode baseline

**Time per output token (TPOT)** was about 18-19 ms/token by bucket median in
this run. This suggests similar decode latency for these particular examples,
not that context length has no effect on decode. Answers are short and the
measurement includes host and synchronization overhead.

The first token is measured as TTFT. TPOT is the average interval between the
first and last output tokens; an EOS token counts if generated. Prompt
tokenization, model loading, network time, and request queueing are not included.

### 3. Observed increasing memory usage

Peak PyTorch **allocated** GPU memory increased from 3.06 to 3.50 GiB across
the bucket maxima. The larger KV cache is one contributor; the measurement
also includes the loaded model and other tensors. It is not GPU-wide memory
usage or PyTorch's reserved-memory figure.

### 4. Learned that answer-overlap F1 needs inspection

The script compares normalized words in the response with reference answers.
It is a helpful diagnostic, but it does not understand meaning:

- A correct answer using an en dash in a year instead of the reference's
  hyphen scored **0.154**, with extra wording also affecting the score.
- An answer with the wrong year scored **0.875** because much of the rest of
  the sentence matched the reference.
- A response that named only one of several reference support options was
  incomplete, even though its overlap score was nonzero.

Therefore the bucket F1 values above are **not percentages of questions
answered correctly**. Inspect the question, reference, and model response in
the JSON before making quality claims. These small results are not official
LongBench leaderboard scores.

### 5. Confirmed the setup is usable, not yet portable

The same six prompts produced the same answers in multiple runs. Their
six-question baseline and repeat had similar median TTFT values: roughly
152/151 ms, 266/265 ms, and 542/541 ms across the three buckets. This is
encouraging repeatability on one GPU, but two runs do not establish stable
latency distributions.

This validates a starting point on **CUDA**. Apple MPS and TPU are not yet
implemented or validated; future comparisons must record their runtime,
precision, timing boundaries, and differences in available memory metrics.

## What the current experiment does with the KV cache

For each question, [generate()](real_model_longbench.py) starts with an empty
cache. The first forward pass processes the complete prompt and returns its
keys and values. Each subsequent decode pass supplies the previous cache and
the last generated token, then saves the updated cache for the next token.

This avoids recomputing the full prompt's keys and values for every token
**within the same answer**. The cache is temporary GPU state, not a saved part
of the model weights or the result JSON. A fresh cache is created for the next
question. We did **not** measure a cache-disabled comparison, so these results
do not quantify the cache's speedup.

The script loads the model once and processes questions sequentially. It is
not an HTTP server, does not accept concurrent requests, and does not implement
batching or reuse a document's prefix across separate questions.

## Limitations and future experiments

The current timings are local batch-one inference, not end-to-end serving
measurements. They exclude queueing and network time; a short warm-up does not
guarantee every prompt shape is fully warmed up. We have no latency
distribution under load, concurrent throughput, or production SLO result.

The next experiments are **proposals, not implemented or measured yet**:

1. **Controlled context length:** use the same question and relevant material
   with different context lengths, and keep track of any added material.
   Compare TTFT, TPOT, memory, and answer content.
2. **Prefix reuse:** ask several questions about the same document, comparing
   fresh prefill per question against reuse of an identical document prefix.
   Include the one-time prefix-build cost, total time, memory, and answer
   correctness. Make sure per-question decode state does not leak between
   questions.
3. **Batching:** compare sequential and batched questions at different batch
   sizes. Report per-request latency, aggregate throughput, and peak memory;
   batching need not reuse a shared prefix.
4. **Combined approach:** compare batching with prefix reuse only after
   verifying whether the implementation truly shares or duplicates the
   prefix in memory.
5. **Other devices:** repeat a well-defined workload on Apple MPS and Kaggle
   TPU, reporting cold/compilation and warmed-up timings separately where
   relevant. Controlled and device-tuned comparisons should be separate.

These follow-ups turn this baseline into a way to study *which technique*
improves a workload and what it costs, rather than assuming that a longer prompt,
larger batch, or cache automatically produces a specific outcome.
