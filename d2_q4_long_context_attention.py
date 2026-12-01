"""Day 2 Q4 - 128k-context attention: where does the time go and what do the fixes buy?
  A) naive attention (materialises S x S) vs FlashAttention-style SDPA: time + peak memory vs sequence length (prefill)
  B) sliding-window attention cost (window W) vs full: FLOPs/time saved, and what recall you give up (needle test below)
  C) decode attention reads KV: time vs context, and what INT8-KV (half the bytes) buys
  D) chunked prefill: total time vs worst single stall (the TTFT/TPOT protection)
Context length is capped to fit a 16 GB T4; set LONG=1 for bigger sweeps on bigger GPUs."""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
env_info(); dev, dt = DEVICE, DTYPE; H, hd = (16, 64) if CUDA else (4, 32)
seqs = [512, 1024, 2048, 4096, 8192] if CUDA else [128, 256, 512]
if CUDA and os.environ.get("LONG") == "1": seqs += [16384]

def naive(q, k, v):
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]); T = q.shape[2]
    s = s.masked_fill(torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), 1), float("-inf")); return s.softmax(-1) @ v
def window_attn(q, k, v, W):  # NOTE: timing/FLOPs demo only - first block can see zero-padded keys
                                     # block-local causal attention: each block attends to itself + previous block
    B, h, T, d = q.shape; nb = T // W; qb, kb, vb = (t.view(B, h, nb, W, d) for t in (q, k, v))
    kk = torch.cat([F.pad(kb[:, :, :-1], (0, 0, 0, 0, 1, 0)), kb], 3); vv = torch.cat([F.pad(vb[:, :, :-1], (0, 0, 0, 0, 1, 0)), vb], 3)
    i = torch.arange(W, device=q.device); j = torch.arange(2 * W, device=q.device); mask = (j[None] <= i[:, None] + W) & (j[None] > i[:, None])
    return F.scaled_dot_product_attention(qb, kk, vv, attn_mask=mask).view(B, h, T, d)

rowsA = []
for T in seqs:
    q, k, v = (torch.randn(1, H, T, hd, device=dev, dtype=dt) for _ in range(3)); row = dict(seq=T)
    for name, fn in [("naive", lambda: naive(q, k, v)), ("sdpa(flash)", lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)),
                     ("window512", lambda: window_attn(q, k, v, min(512, T // 2)))]:
        try:
            reset_peak(); row[name + "_ms"] = med(bench(fn, warmup=2, iters=5)); row[name + "_GiB"] = mem_peak_gib()
        except torch.cuda.OutOfMemoryError: row[name + "_ms"] = float("nan"); row[name + "_GiB"] = float("nan"); torch.cuda.empty_cache()
    rowsA.append(row); del q, k, v
print("\n[A/B] prefill attention, 1 layer, batch 1"); table(rowsA); save_csv("d2_attention_prefill.csv", rowsA)

# ---- B2: recall of sliding window = 0 beyond the window. Tiny needle test:
T = 1024 if CUDA else 256; W = 128
q = torch.randn(1, 1, T, hd, device=dev, dtype=torch.float32); k = torch.randn(1, 1, T, hd, device=dev, dtype=torch.float32); v = torch.arange(T, device=dev, dtype=torch.float32)[None, None, :, None].expand(1, 1, T, hd).contiguous()
k[0, 0, 10] = q[0, 0, -1] * 3                                  # the "needle" at position 10 matches the last query strongly
full = F.scaled_dot_product_attention(q, k, v, is_causal=True)[0, 0, -1, 0].item()
mask = torch.ones(T, T, dtype=torch.bool, device=dev).tril().triu(-W + 1); win = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)[0, 0, -1, 0].item()
print(f"\n[B2] needle at pos 10, query at pos {T-1}: full attention attends to token ~{full:.0f} (the needle=10), sliding window W={W} returns ~{win:.0f} -> long-range recall lost")

# ---- C: decode KV read time vs context, fp16 vs int8-KV (read int8, dequant in kernel -> emulate bytes only)
rowsC = []
for ctx in ([2048, 8192, 16384, 32768] if CUDA else [256, 1024]):
    try:
        K = torch.randn(1, H, ctx, hd, device=dev, dtype=dt); V = torch.randn_like(K); qd = torch.randn(1, H, 1, hd, device=dev, dtype=dt)
        t16 = med(bench(lambda: F.scaled_dot_product_attention(qd, K, V), warmup=3, iters=20))
        Kh, Vh = K[:, :, :ctx // 2].contiguous(), V[:, :, :ctx // 2].contiguous()        # fp16 attention at ctx/2 reads the same bytes as INT8-KV at ctx
        thalf = med(bench(lambda: F.scaled_dot_product_attention(qd, Kh, Vh), warmup=3, iters=20))
        rowsC.append(dict(ctx=ctx, kv_MiB=2 * K.numel() * K.element_size() / 2**20, fp16_attn_ms=t16, same_bytes_as_int8KV_ms=thalf)); del K, V, Kh, Vh
    except torch.cuda.OutOfMemoryError: break
print("\n[C] decode attention (1 token) vs context"); table(rowsC); print("   -> decode time ~ linear in context (pure bandwidth). INT8-KV reads half the bytes: compare fp16_attn_ms with same_bytes_as_int8KV_ms (the best case, before dequant overhead and accuracy risk).")

# ---- D: chunked prefill - same total work, bounded worst-case stall
T = 8192 if CUDA else 512; chunk = 1024 if CUDA else 128
q, k, v = (torch.randn(1, H, T, hd, device=dev, dtype=dt) for _ in range(3))
def full_prefill(): return F.scaled_dot_product_attention(q, k, v, is_causal=True)
def chunk_times():
    ts = []
    for s in range(0, T, chunk):
        e = s + chunk; i = torch.arange(s, e, device=dev)[:, None]; j = torch.arange(e, device=dev)[None]
        m = j <= i
        ts.append(med(bench(lambda: F.scaled_dot_product_attention(q[:, :, s:e], k[:, :, :e], v[:, :, :e], attn_mask=m), warmup=1, iters=3)))
    return ts
tf = med(bench(full_prefill, warmup=2, iters=5)); tc = chunk_times()
print(f"\n[D] prefill {T} tokens: one shot {tf:.2f} ms (the decode batch is STALLED that long) | chunked({chunk}) total {sum(tc):.2f} ms, worst single chunk {max(tc):.2f} ms")
print("   -> chunking does not reduce total attention work (can add overhead); it bounds the stall other users see.")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for n in ["naive", "sdpa(flash)", "window512"]: ax[0].plot([r["seq"] for r in rowsA], [r[n + "_ms"] for r in rowsA], "o-", label=n)
ax[0].set(xscale="log", yscale="log", xlabel="sequence", ylabel="ms", title="Prefill attention time"); ax[0].legend()
for n in ["naive", "sdpa(flash)", "window512"]: ax[1].plot([r["seq"] for r in rowsA], [r[n + "_GiB"] for r in rowsA], "o-", label=n)
ax[1].set(xscale="log", xlabel="sequence", ylabel="peak GiB", title="Peak memory"); plot_save(fig, "d2_attention.png")
