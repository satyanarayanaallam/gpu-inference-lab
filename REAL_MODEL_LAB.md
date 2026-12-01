# Real-model lab: LongBench-E baseline (stage 1)

This is an opt-in companion to the existing Days 1-3 labs. It uses a real
language model and real questions with different document lengths. The first
stage runs on **one NVIDIA CUDA GPU**. Apple MPS, Kaggle TPU, MMLU, and
quantization are later stages; none are implemented by this script.

## What we are trying to learn

For each document and question, we ask:

1. How many tokens does the complete formatted prompt have?
2. How long until the model produces its first token?
3. How long, on average, does each later token take?
4. How much GPU memory does PyTorch allocate?
5. How closely does the answer match the dataset's reference answers?

Predict the trends first. For example, would you expect a longer prompt to
increase time to first token, time per output token, or both? Run the experiment,
inspect individual answers, and then compare your observations with your
prediction. These are measurements of one model and one workload, not
universal rules.

## The model and dataset

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`, pinned to Hugging Face revision
  `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, using FP16 and batch size 1.
  [Model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
- **Data:** the English MultiFieldQA subset of
  [LongBench-E](https://huggingface.co/datasets/zai-org/LongBench), a
  length-diverse long-context benchmark. Each example has a document, a
  question, and reference answers. We read only `data/multifieldqa_en_e.jsonl`
  from the authors' archive; we do not extract the archive.
- **Metric:** normalized word-overlap F1 against the best matching reference,
  following the QA metric described by the
  [LongBench evaluator](https://github.com/THUDM/LongBench/tree/main/LongBench).
  F1 is a useful diagnostic, not a perfect judge of correctness.

This is a small, exploratory **LongBench-E-based** experiment, not an official
leaderboard evaluation: the prompt, sample, and generation limit differ from
the benchmark's full evaluation. Do not compare its scores directly to published
leaderboards. Other content and task-difficulty differences can affect quality
between length buckets, so a quality difference does not prove that length
alone caused it.

## Before running

In WSL, activate the environment you already created:

```bash
source ~/gpulab/bin/activate
cd "/mnt/d/Projects/Python/Inference Engineering/gpu_practice_days1-3/gpu_practice"
```

Stage 1 needs PyTorch with working CUDA and Hugging Face Transformers. It does
**not** need the `datasets` package. Once you are ready to install Transformers
in this virtual environment, the command is:

```bash
python -m pip install "transformers>=4.43,<5"
```

The script itself does not install packages. The first model load requires
several gigabytes of free disk space and an internet connection if the pinned
model is not already cached. Hugging Face caches the weights locally; inference
itself runs locally, not through a remote inference API.

The dataset page's old loading script is unsupported by recent versions of
`datasets`, so obtain the authors' public archive separately when ready:

```bash
mkdir -p data
curl -L --fail -o data/longbench-data.zip \
  https://huggingface.co/datasets/zai-org/LongBench/resolve/4a90f81c8db79f60c15f77dcd207a1099038c775/data.zip
```

The archive is roughly 114 MB. This command downloads public data; review your
disk space and the dataset terms before running it. The script records the
archive's SHA-256 hash in the result. It never downloads the dataset itself.

## Run the experiment

Start with two questions per bucket, at most six questions in total:

```bash
python real_model_longbench.py \
  --data-zip data/longbench-data.zip \
  --output results/longbench-baseline.json \
  --allow-model-download
```

`--allow-model-download` explicitly permits Hugging Face to download the pinned
model and tokenizer. Without it, the script requires both to be cached and
fails if they are missing. It never overwrites an existing result file: choose a
new `--output` path for each run. You can run `python real_model_longbench.py
--help` to see the options.

Use the same seed and bucket size for later comparisons:

```bash
python real_model_longbench.py \
  --data-zip data/longbench-data.zip \
  --output results/longbench-repeat.json \
  --per-bucket 2 --seed 42 --max-new-tokens 32
```

The second command assumes the model is already cached. If your GPU runs out
of memory, the error is surfaced; don't compare a silently truncated prompt to
the original. Reduce the workload only after understanding which setting
changed. A shorter output limit reduces decode work but does not reduce the
original prompt's prefill memory.

## What the code does

1. Reads the ZIP and validates the expected fields. It formats each question
   and document using the tokenizer's Qwen chat template, **then** counts
   tokens. The dataset's own `length` field uses a different unit, so we don't
   use it to create buckets.
2. Groups complete prompts into **1-2048**, **2049-4096**, and **4097-8192**
   tokens. Prompts outside those bounds are excluded, not truncated. The script
   prints candidate counts and warns about underfilled buckets. Within each
   bucket, sorted IDs and a fixed seed determine the chosen examples.
3. Loads the model on CUDA, checks its context limit, and warms up using a short
   prefix. There is no CPU fallback or unrequested model download.
4. For each question, runs greedy, batch-one generation. The first model
   forward pass processes the full prompt (**prefill**); later passes use the
   KV cache and one previously generated token (**decode**). The script applies
   Qwen's output head only to the last hidden state, avoiding a large,
   unnecessary prompt-length-by-vocabulary logits tensor.
5. Scores the raw answer, then saves individual measurements and a per-bucket
   summary as JSON. The summary uses medians for timing, mean F1, and the
   largest observed allocated-memory peak. Missing buckets do not have a
   summary. Refer to the saved example IDs when comparing devices later.

## Understanding the measurements

The input is tokenized and moved onto the GPU **before** timing starts. Each
sample starts after CUDA synchronization. The timer stops at each generated
token after greedy selection, transfer of that token ID to the host, and CUDA
synchronization. Results therefore include model execution and relevant
per-token Python/host overhead, but exclude tokenization, model loading,
response text decoding, and dataset loading.

- **TTFT (`ttft_ms`):** elapsed time from the start of the first forward pass
  until the first token is available to the host. This includes prefill. It
  does not include server queueing, network time, or tokenization.
- **TPOT (`tpot_ms`):** elapsed time from the first to the final generated token,
  divided by the number of subsequent tokens. If only one token was generated,
  TPOT is `null`, not zero. The end-of-sequence token is counted if generated.
- **Generation (`generation_ms`):** elapsed time from starting the first pass
  until the final token is available. It includes intervals between tokens but
  excludes decoding token IDs to text.
- **Memory (`peak_allocated_gib`):** peak PyTorch CUDA tensor allocation during
  generation, including the loaded model and prepared input. This is not total
  device memory usage, reserved allocator memory, or a portable MPS/TPU metric.
- **F1 (`answer_f1`):** normalized word overlap, from 0 to 1. Look at the
  response and reference too: extra words, paraphrases, and multiple valid
  answers can make automatic scoring misleading.

Each question is measured once after a short warm-up; with this small sample,
the bucket medians are illustrative. No p95/p99, throughput under concurrent
load, or server-level SLO is measured. Different documents and output lengths
also make a cross-bucket comparison less controlled than a same-input
experiment. First-use kernels for a new shape can still add overhead.

## What to inspect together

Open the JSON and compare:

1. `metadata.candidate_counts` and each example's `prompt_tokens`: what was
   actually selected?
2. The `question`, `references`, `response`, and `answer_f1`: is the score a
   reasonable description of the answer?
3. `ttft_ms` versus prompt length: did the predicted trend appear?
4. `tpot_ms`, generated-token count, and `ended_with_eos`: was the answer long
   enough for TPOT to be informative, or did the output cap stop it?
5. `peak_allocated_gib`: how much memory did this workload require?

Don't send private documents or model outputs to a third-party service. The
included workflow downloads public model/data files but performs inference
locally.
