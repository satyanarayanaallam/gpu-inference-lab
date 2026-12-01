"""Day 2 Q1 - build the roofline for YOUR GPU and place real kernels on it.
Steps: (1) measure peak FP16 tensor-core FLOPS (big GEMM) and peak bandwidth (large copy) -> ridge point = peak_flops/peak_bw;
(2) time a set of ops, compute arithmetic intensity (FLOP/byte) and achieved FLOPS; (3) classify each as memory-/compute-bound; plot."""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
env_info(); dev, dt = DEVICE, DTYPE; bpe = 2 if CUDA else 4; S = 1 if not QUICK else 0.1

n = 8192 if CUDA else 1024
a, b = torch.randn(n, n, device=dev, dtype=dt), torch.randn(n, n, device=dev, dtype=dt)
t = med(bench(lambda: a @ b, warmup=3, iters=10)); PEAK_F = 2 * n**3 / t * 1e3
big = torch.empty(2**28 if CUDA else 2**24, device=dev, dtype=torch.uint8); big2 = torch.empty_like(big)
t = med(bench(lambda: big2.copy_(big), warmup=3, iters=10)); PEAK_B = 2 * big.numel() / t * 1e3
print(f"measured peak: {PEAK_F/1e12:.1f} TFLOPS (GEMM {n}^3)  |  {PEAK_B/1e9:.0f} GB/s (copy)  |  ridge = {PEAK_F/PEAK_B:.0f} FLOP/byte")
print("compare with the datasheet - if you reach <70% of it, check clocks/power throttling (nvidia-smi -q -d CLOCK,PERFORMANCE)")

R = []
def add(name, fn, flops, nbytes):
    ms = med(bench(fn, warmup=3, iters=10)); ai = flops / nbytes
    R.append(dict(op=name, ms=ms, AI=ai, TFLOPS=flops / ms / 1e9, GBps=nbytes / ms / 1e6,
                  pct_of_roof=100 * (flops / (ms * 1e-3)) / min(PEAK_F, ai * PEAK_B), bound="memory" if ai < PEAK_F / PEAK_B else "compute"))
N = 2**24 if CUDA else 2**20
x = torch.randn(N, device=dev, dtype=dt); y = torch.randn(N, device=dev, dtype=dt)
add("vector add", lambda: x + y, N, 3 * N * bpe)
add("gelu", lambda: F.gelu(x), 8 * N, 2 * N * bpe)
h = torch.randn(8192 if CUDA else 512, 4096 if CUDA else 256, device=dev, dtype=dt); r, c = h.shape
add("softmax", lambda: F.softmax(h, -1), 5 * r * c, 2 * r * c * bpe)
add("layernorm", lambda: F.layer_norm(h, (c,)), 8 * r * c, 2 * r * c * bpe)
K = 4096 if CUDA else 256
for M in ([1, 8, 64, 256, 1024, 4096] if CUDA else [1, 8, 64, 256]):
    A, W = torch.randn(M, K, device=dev, dtype=dt), torch.randn(K, K, device=dev, dtype=dt)
    add(f"GEMM M={M} (x[{M},{K}]@W[{K},{K}])", lambda: A @ W, 2 * M * K * K, (M * K + K * K + M * K) * bpe)
table(R, ["op", "ms", "AI", "TFLOPS", "GBps", "bound", "pct_of_roof"]); save_csv("d2_roofline.csv", R)

fig, ax = plt.subplots(figsize=(8, 5)); xs = np.logspace(-1, 4, 200)
ax.loglog(xs, np.minimum(PEAK_F / 1e12, xs * PEAK_B / 1e12), "k-", lw=2, label="roofline"); ax.axvline(PEAK_F / PEAK_B, color="gray", ls=":")
for r_ in R: ax.loglog(r_["AI"], r_["TFLOPS"], "o"); ax.annotate(r_["op"].split(" (")[0], (r_["AI"], r_["TFLOPS"]), fontsize=7)
ax.set(xlabel="arithmetic intensity (FLOP/byte)", ylabel="achieved TFLOPS", title="Roofline - your GPU"); ax.legend(); plot_save(fig, "d2_roofline.png")
print("\nINTERPRET: dots on the sloped part are memory-bound (fix bytes: fusion, layout, quantisation). Dots far BELOW the roof at high AI are inefficient compute kernels\n"
      "(check tensor cores / shapes). M=1 GEMM is the decode case: its AI is ~1 FLOP/byte -> pinned to the bandwidth line.")
