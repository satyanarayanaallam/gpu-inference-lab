"""Shared helpers: device setup, timing, a tiny decoder-only LLM with a KV cache.
Everything here runs on a CUDA GPU (T4 / L4 / A10 / ... ) and falls back to CPU with tiny sizes
so you can sanity-check scripts anywhere. Set QUICK=1 to shrink problem sizes further."""
import os, time, math, json, subprocess, statistics
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if CUDA else "cpu")
DTYPE = torch.float16 if CUDA else torch.float32
QUICK = os.environ.get("QUICK", "0") == "1" or not CUDA
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".", "results")
os.makedirs(RESULTS, exist_ok=True)

def sync():
    if CUDA: torch.cuda.synchronize()

def env_info():
    if CUDA:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} | {p.total_memory/2**30:.1f} GiB | SMs {p.multi_processor_count} | "
              f"cc {p.major}.{p.minor} | torch {torch.__version__} | CUDA {torch.version.cuda} | GPUs: {torch.cuda.device_count()}")
    else:
        print(f"NO GPU - CPU smoke-test mode (tiny sizes, numbers are NOT meaningful). torch {torch.__version__}")

def bench(fn, warmup=5, iters=20):
    """Per-call latency in ms (CUDA events on GPU). Warm-up calls are discarded."""
    for _ in range(warmup): fn()
    sync(); out = []
    for _ in range(iters):
        if CUDA:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize(); out.append(s.elapsed_time(e))
        else:
            t = time.perf_counter(); fn(); out.append((time.perf_counter() - t) * 1e3)
    return out

def pct(xs, q): return float(np.percentile(xs, q))
def med(xs): return float(statistics.median(xs))
def gib(x): return x / 2**30
def mem_peak_gib(): return gib(torch.cuda.max_memory_allocated()) if CUDA else 0.0
def reset_peak():
    if CUDA: torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()

def save_csv(name, rows):
    import csv
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"[saved] {path}")

def table(rows, cols=None):
    cols = cols or list(rows[0].keys())
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    w = {c: max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols}
    print(" | ".join(c.ljust(w[c]) for c in cols)); print("-+-".join("-" * w[c] for c in cols))
    for r in rows: print(" | ".join(fmt(r[c]).ljust(w[c]) for c in cols))

def plot_save(fig, name):
    path = os.path.join(RESULTS, name); fig.savefig(path, dpi=130, bbox_inches="tight"); print(f"[saved] {path}")
    try:
        import matplotlib.pyplot as plt; plt.show()
    except Exception: pass

# ---------------------------------------------------------------- tiny decoder-only LLM
def model_cfg():
    if QUICK:  return dict(layers=2, d=256, heads=4, vocab=1000)
    return dict(layers=16, d=2048, heads=16, vocab=32000)   # ~0.9B params, ~1.7 GB in fp16

class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.up, s.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)
    def forward(s, x, kv, pos):
        B, T, D = x.shape; h = s.h
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, h, D // h).permute(2, 0, 3, 1, 4)
        kv[0][:, :, pos:pos + T] = k; kv[1][:, :, pos:pos + T] = v            # write into pre-allocated cache
        K, V = kv[0][:, :, :pos + T], kv[1][:, :, :pos + T]
        a = F.scaled_dot_product_attention(q, K, V, is_causal=(pos == 0 and T > 1))
        x = x + s.o(a.transpose(1, 2).reshape(B, T, D))
        return x + s.down(F.gelu(s.up(s.ln2(x))))

class MiniLM(nn.Module):
    def __init__(s, layers, d, heads, vocab):
        super().__init__(); s.L, s.d, s.h = layers, d, heads
        s.emb = nn.Embedding(vocab, d); s.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        s.lnf = nn.LayerNorm(d); s.head = nn.Linear(d, vocab, bias=False)
    def new_cache(s, B, tmax):
        shp = (B, s.h, tmax, s.d // s.h)
        return [(torch.empty(shp, device=DEVICE, dtype=DTYPE), torch.empty(shp, device=DEVICE, dtype=DTYPE)) for _ in range(s.L)]
    @torch.no_grad()
    def forward(s, ids, cache, pos):
        x = s.emb(ids)
        for b, kv in zip(s.blocks, cache): x = b(x, kv, pos)
        return s.head(s.lnf(x[:, -1]))                                       # logits for the last position only
    def kv_bytes_per_token(s): return 2 * s.L * s.d * (2 if CUDA else 4)
    def weight_bytes(s): return sum(p.numel() for p in s.parameters()) * (2 if CUDA else 4)

def make_model(**over):
    c = {**model_cfg(), **over}
    torch.manual_seed(0)
    return MiniLM(**c).to(DEVICE, DTYPE).eval()

def rand_ids(B, T, vocab): return torch.randint(0, vocab, (B, T), device=DEVICE)
