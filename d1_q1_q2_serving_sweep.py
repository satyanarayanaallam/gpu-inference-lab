"""Day 1 Q1/Q2 - TTFT split, decode batching, KV-cache pressure.
Claims under test: (a) TTFT = queue + prefill, prefill grows with prompt length;
(b) decode tokens/s rises with batch then flattens while KV memory keeps growing;
(c) KV memory (not RPS) caps concurrency; paged allocation fits more sequences than max-len reservation."""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

env_info(); m = make_model(); V = model_cfg()["vocab"]
print(f"weights {gib(m.weight_bytes()):.2f} GiB | KV per token {m.kv_bytes_per_token()/2**10:.0f} KiB")

# ---- (a) prefill time vs prompt length (batch=1)  -> the compute part of TTFT
lens = [16, 32, 64] if QUICK else [128, 256, 512, 1024, 2048]
pre = []
for T in lens:
    ids = rand_ids(1, T, V); c = m.new_cache(1, T + 8)
    ms = med(bench(lambda: m(ids, c, 0), warmup=2, iters=5))
    pre.append(dict(prompt_len=T, prefill_ms=ms, tok_per_s=T / ms * 1e3))
print("\n[Q2] Prefill (TTFT compute part) vs prompt length"); table(pre)

# ---- (b) decode step time vs batch (context already filled)
ctx = 64 if QUICK else 512
batches = [1, 2, 4, 8] if QUICK else [1, 2, 4, 8, 16, 32, 64, 96]
dec = []
for B in batches:
    try:
        reset_peak(); c = m.new_cache(B, ctx + 8); m(rand_ids(B, ctx, V), c, 0)
        tok = rand_ids(B, 1, V); pos = [ctx]
        def step(): m(tok, c, pos[0])             # same position each call = same work; no cache growth
        ms = med(bench(step, warmup=3, iters=10))
        dec.append(dict(batch=B, tpot_ms=ms, tok_per_s=B / ms * 1e3,
                        kv_gib=B * (ctx + 8) * m.kv_bytes_per_token() / 2**30, peak_gib=mem_peak_gib()))
        del c
    except torch.cuda.OutOfMemoryError:
        print(f"OOM at batch {B} -> KV cache is the wall"); break
print(f"\n[Q1/Q2] Decode, context={ctx}"); table(dec)
for a, b in zip(dec, dec[1:]):
    print(f"  batch {a['batch']:>3}->{b['batch']:<3}: tokens/s x{b['tok_per_s']/a['tok_per_s']:.2f}  TPOT x{b['tpot_ms']/a['tpot_ms']:.2f}")

# ---- (c) concurrency ceiling: max-len reservation vs paged
free = (torch.cuda.get_device_properties(0).total_memory * 0.9 if CUDA else 8 * 2**30) - m.weight_bytes()
max_len, avg_len = 4096, 700
kv_tok = m.kv_bytes_per_token()
naive, paged = int(free // (max_len * kv_tok)), int(free // (avg_len * 1.04 * kv_tok))   # ~4% page-internal waste
print(f"\n[Q1] Free for KV: {gib(free):.1f} GiB -> concurrent sequences: reserve-max-len={naive}, paged(avg {avg_len} tok)={paged}  (x{paged/max(naive,1):.1f})")

fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot([r["prompt_len"] for r in pre], [r["prefill_ms"] for r in pre], "o-"); ax[0].set(title="Prefill latency vs prompt", xlabel="prompt tokens", ylabel="ms")
ax[1].plot([r["batch"] for r in dec], [r["tok_per_s"] for r in dec], "o-"); ax[1].set(title="Decode tokens/s vs batch", xlabel="batch", ylabel="tok/s", xscale="log", xticks=[r["batch"] for r in dec]); ax[1].set_xticklabels([r["batch"] for r in dec])
ax[2].plot([r["batch"] for r in dec], [r["tpot_ms"] for r in dec], "o-", label="TPOT ms"); ax2 = ax[2].twinx(); ax2.plot([r["batch"] for r in dec], [r["kv_gib"] for r in dec], "r--", label="KV GiB"); ax[2].set(title="TPOT and KV memory vs batch", xlabel="batch", ylabel="ms"); ax2.set_ylabel("KV GiB")
plot_save(fig, "d1_q1_q2_serving_sweep.png"); save_csv("d1_decode_sweep.csv", dec); save_csv("d1_prefill_sweep.csv", pre)
