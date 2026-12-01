"""Day 1 Q4 - why TP4 -> TP8 barely helps, and how to PROVE it.
Run A (any machine, 1 process):  python d1_q4_tp_scaling.py
    measures the compute of ONE tensor-parallel shard of an MLP block (weights/N) on your GPU for several batch sizes,
    and combines it with an all-reduce cost model (ring: 2*(N-1)/N * bytes / bandwidth + latency*...) for NVLink-like vs PCIe-like links.
Run B (multi-GPU, e.g. Kaggle 2xT4):  torchrun --nproc_per_node=2 d1_q4_tp_scaling.py
    ALSO measures the real NCCL all-reduce time for the per-layer message size, so the model is replaced by data.
Prediction to check: speedup flattens first for small batch, small d_model, and slow links; comm fraction -> dominates."""
from common import *
import torch.distributed as dist
RANK, WORLD = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
if WORLD > 1:
    dist.init_process_group("nccl" if CUDA else "gloo"); torch.cuda.set_device(RANK) if CUDA else None
dev = torch.device(f"cuda:{RANK}") if CUDA else torch.device("cpu")
if RANK == 0: env_info()

d = 512 if QUICK else 4096; layers = 32; dt = DTYPE
bytes_per_el = 2 if CUDA else 4
LINKS = {"NVLink-ish 300 GB/s": (300e9, 5e-6), "PCIe-ish 12 GB/s": (12e9, 15e-6), "cross-node 25 GB/s": (25e9, 30e-6)}

def shard_time_ms(tokens, N):
    """one transformer layer's matmuls on a 1/N shard: qkv+o (4 d^2) + mlp (8 d^2) split across N ranks"""
    x = torch.randn(tokens, d, device=dev, dtype=dt); a = torch.randn(tokens, d // N, device=dev, dtype=dt); h = torch.randn(tokens, 4 * d // N, device=dev, dtype=dt)
    wq = torch.randn(d, 3 * d // N, device=dev, dtype=dt); wo = torch.randn(d // N, d, device=dev, dtype=dt)
    wu = torch.randn(d, 4 * d // N, device=dev, dtype=dt); wd = torch.randn(4 * d // N, d, device=dev, dtype=dt)
    def f(): x @ wq; a @ wo; x @ wu; h @ wd          # qkv, attn-out, mlp-up, mlp-down shards (attention core itself omitted)
    return med(bench(f, warmup=3, iters=10))

def ring_ms(nbytes, N, bw, lat): return 0 if N == 1 else (2 * (N - 1) / N * nbytes / bw + 2 * (N - 1) * lat) * 1e3

rows = []
for tokens in ([16, 256] if QUICK else [8, 64, 512, 4096]):                  # tokens in flight (decode batch ... prefill chunk)
    base = {}
    for N in [1, 2, 4, 8]:
        comp = shard_time_ms(tokens, N); msg = tokens * d * bytes_per_el
        for lname, (bw, lat) in LINKS.items():
            comm = 2 * ring_ms(msg, N, bw, lat)                                     # 2 all-reduces per layer (attn out, mlp out)
            t = comp + comm
            if N == 1: base[lname] = t
            rows.append(dict(tokens=tokens, TP=N, link=lname, compute_ms=comp, comm_ms=comm, comm_frac=comm / t, speedup=base[lname] / t))
if RANK == 0:
    for tok in sorted({r["tokens"] for r in rows}):
        print(f"\n=== tokens in flight = {tok} (per-layer ms, model with assumed link) ==="); table([r for r in rows if r["tokens"] == tok and r["TP"] > 1],
              ["TP", "link", "compute_ms", "comm_ms", "comm_frac", "speedup"])
    save_csv("d1_tp_scaling_model.csv", rows)

# ---- real all-reduce measurement (multi-GPU only)
if WORLD > 1:
    out = []
    for tokens in [8, 64, 512, 4096]:
        t = torch.ones(tokens, d, device=dev, dtype=dt)
        ms = med(bench(lambda: (dist.all_reduce(t), None)[1], warmup=5, iters=30)); gbps = t.numel() * bytes_per_el / ms / 1e6
        out.append(dict(tokens=tokens, msg_KiB=t.numel() * bytes_per_el / 1024, allreduce_ms=ms, eff_GBps=gbps))
    if RANK == 0:
        print(f"\n=== REAL all-reduce, world={WORLD} ==="); table(out); save_csv("d1_real_allreduce.csv", out)
        print("Plug the measured ms into comm_ms above (x2 per layer). Small messages are LATENCY-bound -> TP gets worse as N grows, regardless of link speed.")
    dist.destroy_process_group()
elif RANK == 0: print("\n(single process: no real all-reduce measured. On Kaggle 2xT4 run:  torchrun --nproc_per_node=2 d1_q4_tp_scaling.py)")
