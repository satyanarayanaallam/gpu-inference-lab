"""Day 2 Q3 - prove 'launch-bound', then compare fixes: eager vs fused (torch.compile) vs CUDA Graph.
Proof = GPU-busy fraction from torch.profiler (sum of kernel time / wall time) + kernel duration distribution.
Contrast case: one big matmul (slow kernel, GPU ~100% busy) so you can SEE the difference between 'slow kernel' and 'launch overhead'."""
from common import *
from torch.profiler import profile, ProfilerActivity
env_info(); dev, dt = DEVICE, DTYPE
n_ops = 60; size = (256, 256) if CUDA else (64, 64)
x0 = torch.randn(*size, device=dev, dtype=dt)

def chain(x):                                   # many tiny elementwise kernels, typical of un-fused layers
    for i in range(n_ops // 3):
        x = x * 1.0001; x = x + 0.0001; x = torch.relu(x)
    return x

def busy_fraction(fn, iters=20):
    fn(); sync()
    with profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if CUDA else [])) as prof:
        t0 = time.perf_counter()
        for _ in range(iters): fn()
        sync(); wall = (time.perf_counter() - t0) * 1e6
    try: evs = prof.key_averages()
    except Exception: return float('nan'), float('nan'), 0
    tt = lambda e: getattr(e, "device_time_total", None) if hasattr(e, "device_time_total") else getattr(e, "cuda_time_total", 0)   # name differs across torch versions
    try:
        kern = sum(tt(e) for e in evs if e.device_type == torch.autograd.DeviceType.CUDA) if CUDA else float("nan")
        ncalls = sum(e.count for e in evs if e.device_type == torch.autograd.DeviceType.CUDA) if CUDA else 0
    except Exception as ex: print("profiler attribute mismatch on this torch version:", ex); kern, ncalls = float("nan"), 0
    return kern / wall if CUDA else float("nan"), (kern / max(ncalls, 1) if CUDA else float("nan")), ncalls // iters if CUDA else 0

rows = []
def record(name, fn):
    ms = med(bench(fn, warmup=5, iters=30)); busy, avg_us, k = busy_fraction(fn); rows.append(dict(variant=name, ms_per_iter=ms, gpu_busy=busy, avg_kernel_us=avg_us, kernels_per_iter=k))

record("eager small ops", lambda: chain(x0))
try:
    cc = torch.compile(chain); cc(x0); record("torch.compile (fused)", lambda: cc(x0))
except Exception as e: print("torch.compile unavailable here:", str(e)[:120])
if CUDA:
    g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): chain(x0)
    torch.cuda.current_stream().wait_stream(s)
    static = x0.clone()
    with torch.cuda.graph(g): out = chain(static)
    record("CUDA Graph replay (eager kernels)", lambda: g.replay())
big = torch.randn(4096 if CUDA else 512, 4096 if CUDA else 512, device=dev, dtype=dt)
record("CONTRAST: one slow big matmul", lambda: big @ big)
table(rows); save_csv("d2_launch_overhead.csv", rows)
print("\nHOW TO PROVE launch-bound: eager has many kernels (kernels_per_iter ~ n_ops) of a few microseconds each AND gpu_busy well below 1.\n"
      "The contrast row is a SLOW kernel: few kernels, long duration, gpu_busy ~1. CUDA Graph keeps the same kernels but removes launch gaps;\n"
      "torch.compile removes kernels. RISKS to note: Graph = static shapes/addresses, harder debug; compile = recompiles on new shapes, warm-up time.")
if CUDA:                                       # chrome trace you can open in chrome://tracing or perfetto.dev to SEE the gaps
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(5): chain(x0)
        sync()
    p.export_chrome_trace(os.path.join(RESULTS, "d2_eager_trace.json")); print("[saved] results/d2_eager_trace.json  -> open at https://ui.perfetto.dev")
