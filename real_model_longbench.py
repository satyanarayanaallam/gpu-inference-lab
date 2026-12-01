"""Opt-in LongBench-E baseline for Qwen2.5 on one CUDA GPU."""

import argparse
from collections import Counter
import hashlib
import json
import platform
import random
import re
import statistics
import string
import time
import zipfile
from pathlib import Path


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ARCHIVE_MEMBER = "data/multifieldqa_en_e.jsonl"
BUCKETS = ((0, 2048), (2048, 4096), (4096, 8192))


def build_prompt(example):
    return (
        "Read the document and answer the question using the document. "
        "Give a concise answer.\n\n"
        f"Document:\n{example['context']}\n\n"
        f"Question: {example['input']}\nAnswer:"
    )


def prompt_tokens(tokenizer, example):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": build_prompt(example)}],
        tokenize=True,
        add_generation_prompt=True,
    )


def read_examples(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open(ARCHIVE_MEMBER) as source:
            for line_number, line in enumerate(source, 1):
                try:
                    example = json.loads(line)
                    if not all(isinstance(example[k], str) for k in ("_id", "input", "context")):
                        raise ValueError("id, input, and context must be strings")
                    if not isinstance(example["answers"], list) or not example["answers"]:
                        raise ValueError("answers must be a non-empty list")
                    if not all(isinstance(answer, str) for answer in example["answers"]):
                        raise ValueError("answers must contain strings")
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid dataset record on line {line_number}: {exc}") from exc
                yield example


def bucket_name(lower, upper):
    return f"{lower + 1}-{upper}"


def select_examples(examples, tokenizer, per_bucket, seed):
    groups = {bucket_name(lo, hi): [] for lo, hi in BUCKETS}
    skipped = 0
    for example in examples:
        ids = prompt_tokens(tokenizer, example)
        length = len(ids)
        for lower, upper in BUCKETS:
            if lower < length <= upper:
                groups[bucket_name(lower, upper)].append((example, ids))
                break
        else:
            skipped += 1
    rng = random.Random(seed)
    selected, counts = [], {}
    for name, candidates in groups.items():
        counts[name] = len(candidates)
        candidates.sort(key=lambda item: item[0]["_id"])
        rng.shuffle(candidates)
        selected.extend((name, example, ids) for example, ids in candidates[:per_bucket])
    return selected, counts, skipped


def normalized_words(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [word for word in re.sub(r"\b(a|an|the)\b", " ", text).split()]


def answer_f1(prediction, references):
    """Normalized token-overlap F1, taking the best reference."""
    predicted = normalized_words(prediction)
    scores = []
    for reference in references:
        expected = normalized_words(reference)
        overlap = sum((Counter(predicted) & Counter(expected)).values())
        if not predicted or not expected or not overlap:
            scores.append(0.0)
        else:
            precision, recall = overlap / len(predicted), overlap / len(expected)
            scores.append(2 * precision * recall / (precision + recall))
    return max(scores)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate(model, tokenizer, ids, max_new_tokens, torch):
    device = torch.device("cuda:0")
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(input_ids)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
    generated, intervals = [], []
    cache = None
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        start = previous = time.perf_counter()
        for _ in range(max_new_tokens):
            output = model.model(input_ids=input_ids, attention_mask=mask,
                                 past_key_values=cache, use_cache=True, return_dict=True)
            logits = model.lm_head(output.last_hidden_state[:, -1:, :])
            next_token = logits.argmax(dim=-1)
            token_id = next_token.item()
            torch.cuda.synchronize(device)
            now = time.perf_counter()
            intervals.append((now - previous) * 1000)
            previous = now
            generated.append(token_id)
            cache = output.past_key_values
            if token_id in eos_ids:
                break
            input_ids = next_token
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
    return {
        "response": tokenizer.decode(generated, skip_special_tokens=True),
        "generated_tokens_including_eos": len(generated),
        "ended_with_eos": bool(generated and generated[-1] in eos_ids),
        "ttft_ms": intervals[0],
        "tpot_ms": statistics.mean(intervals[1:]) if len(intervals) > 1 else None,
        "generation_ms": (previous - start) * 1000,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
    }


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", type=Path, required=True, help="Local LongBench data.zip")
    parser.add_argument("--output", type=Path, required=True, help="New JSON result file; never overwritten")
    parser.add_argument("--per-bucket", type=positive_int, default=2)
    parser.add_argument("--max-new-tokens", type=positive_int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-model-download", action="store_true",
                        help="Allow Hugging Face to download the pinned model if it is not cached")
    args = parser.parse_args()
    if not args.data_zip.is_file():
        parser.error(f"data ZIP not found: {args.data_zip}")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if not args.output.parent.is_dir():
        parser.error(f"output directory does not exist: {args.output.parent}")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this first-stage experiment requires one CUDA GPU.")
    print("Loading the pinned tokenizer. A download is allowed only with --allow-model-download.", flush=True)
    load_options = {"revision": MODEL_REVISION, "local_files_only": not args.allow_model_download}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **load_options)
    selected, counts, skipped = select_examples(read_examples(args.data_zip), tokenizer,
                                                args.per_bucket, args.seed)
    print(f"Candidates per prompt-token bucket: {counts}; outside limits: {skipped}", flush=True)
    for name, count in counts.items():
        if count < args.per_bucket:
            print(f"WARNING: bucket {name} has only {count} candidates (requested {args.per_bucket}).", flush=True)
    if not selected:
        raise RuntimeError("No examples fit the configured prompt-token buckets.")
    print(f"Selected {len(selected)} examples. Loading the FP16 model on CUDA.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, **load_options)
    model = model.to("cuda:0").eval()
    context_limit = model.config.max_position_embeddings
    if max(len(ids) for _, _, ids in selected) + args.max_new_tokens > context_limit:
        raise ValueError("A selected prompt plus max-new-tokens exceeds the model context limit.")

    print("Warming up using the first 32 tokens of the first selected prompt.", flush=True)
    generate(model, tokenizer, selected[0][2][:32], 2, torch)
    results = []
    for index, (bucket, example, ids) in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {example['_id']} | {len(ids)} prompt tokens", flush=True)
        measurements = generate(model, tokenizer, ids, args.max_new_tokens, torch)
        results.append({
            "id": example["_id"], "bucket": bucket, "prompt_tokens": len(ids),
            "question": example["input"], "references": example["answers"],
            **measurements,
            "answer_f1": answer_f1(measurements["response"], example["answers"]),
        })
    summary = {}
    for name in counts:
        rows = [row for row in results if row["bucket"] == name]
        if rows:
            summary[name] = {
                "count": len(rows),
                "mean_answer_f1": statistics.mean(row["answer_f1"] for row in rows),
                "median_ttft_ms": statistics.median(row["ttft_ms"] for row in rows),
                "median_tpot_ms": statistics.median([row["tpot_ms"] for row in rows if row["tpot_ms"] is not None])
                if any(row["tpot_ms"] is not None for row in rows) else None,
                "max_peak_allocated_gib": max(row["peak_allocated_gib"] for row in rows),
            }
    report = {
        "metadata": {
            "model": MODEL_ID, "model_revision": MODEL_REVISION,
            "dataset_member": ARCHIVE_MEMBER, "dataset_archive_sha256": sha256_file(args.data_zip),
            "device": torch.cuda.get_device_name(0), "precision": "float16", "batch_size": 1,
            "python": platform.python_version(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "transformers": transformers.__version__,
            "seed": args.seed, "per_bucket": args.per_bucket,
            "max_new_tokens": args.max_new_tokens, "candidate_counts": counts,
            "examples_outside_buckets": skipped,
        },
        "summary": summary,
        "examples": results,
    }
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, ensure_ascii=False)
        destination.write("\n")
    print(f"Saved {args.output}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
