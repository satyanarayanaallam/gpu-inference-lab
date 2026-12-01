"""Day 2 Q2 - why decode is memory-bandwidth-bound and why batch size stops helping.
Two separate effects, measured separately:
  (1) WEIGHT reads are amortised over the batch  -> GEMM time ~flat in batch at first, tokens/s rises.
  (2) KV-cache reads are NOT amortised (every sequence has its own KV) -> attention time grows ~linearly with batch*context.
Their sum explains the tokens/s plateau while KV memory keeps growing."""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
env_info(); dev, dt = DEVICE, DTYPE; bpe = 2 if CUDA else 4
D, H, L = (4096, 32, 1) if CUDA else (512, 8, 1); ctx = 2048 if CUDA else 256
Wm = torch.randn(D, 4 * D, device=dev, dtype=dt)                       # one MLP weight, 2*D*4D bytes... read once per step regardless of batch
rows = []
for B in ([1, 2, 4, 8, 16, 32] if QUICK else [1, 2, 4, 8, 16, 32, 64, 128]):
    x = torch.randn(B, D, device=dev, dtype=dt)
    t_w = med(bench(lambda: x @ Wm, warmup=3, iters=15))
    try:
        q = torch.randn(B, H, 1, D // H, device=dev, dtype=dt); K = torch.randn(B, H, ctx, D // H, device=dev, dtype=dt); V = torch.randn_like(K)
        t_kv = med(bench(lambda: F.scaled_dot_product_attention(q, K, V), warmup=3, iters=15)); kvb = 2 * K.numel() * bpe; del K, V
    except torch.cuda.OutOfMemoryError: break
    wb = Wm.numel() * bpe
    rows.append(dict(batch=B, weight_gemm_ms=t_w, weight_GBps=wb / t_w / 1e6, kv_attn_ms=t_kv, kv_GBps=kvb / t_kv / 1e6, kv_MiB=kvb / 2**20,
                     step_ms=t_w + t_kv, tok_per_s=B / (t_w + t_kv) * 1e3))
table(rows); save_csv("d2_decode_bandwidth.csv", rows)
r0, r1 = rows[0], rows[-1]
print(f"\nBatch {r0['batch']}->{r1['batch']}: weight GEMM time x{r1['weight_gemm_ms']/r0['weight_gemm_ms']:.1f}  (prediction: far less than the batch ratio x{r1['batch']//r0['batch']})")
print(f"                  KV attention time x{r1['kv_attn_ms']/r0['kv_attn_ms']:.1f}  (prediction: ~linear in batch)")
print(f"tokens/s x{r1['tok_per_s']/r0['tok_per_s']:.1f} for batch x{r1['batch']//r0['batch']}  -> where does the curve bend? That batch is where KV traffic overtakes weight traffic.")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); bs = [r["batch"] for r in rows]
ax[0].plot(bs, [r["weight_gemm_ms"] for r in rows], "o-", label="weights GEMM"); ax[0].plot(bs, [r["kv_attn_ms"] for r in rows], "s-", label="KV attention"); ax[0].set(xscale="log", yscale="log", xlabel="batch", ylabel="ms", title="Two cost components"); ax[0].legend()
ax[1].plot(bs, [r["tok_per_s"] for r in rows], "o-"); ax[1].set(xscale="log", xlabel="batch", ylabel="tokens/s", title="Decode throughput (model)"); plot_save(fig, "d2_decode_bandwidth.png")
