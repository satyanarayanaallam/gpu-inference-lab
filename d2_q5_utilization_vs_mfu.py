"""Day 2 Q5 - '90% GPU utilisation but users see bad latency'. Demonstrates:
  A) nvidia-smi 'utilization' is ~100% for a kernel that does almost no useful work -> MFU tells the truth
  B) a non-misleading benchmark: warm-up discarded, cold-vs-warm shown, concurrency sweep, p50/p95/p99, hardware metadata
  C) goodput: tokens/s that actually meet the SLO (TTFT and TPOT), vs raw throughput
MFU here = achieved matmul FLOPs / PEAK, where PEAK = best GEMM you can measure on this GPU (honest, no datasheet lookup needed)."""
from common import *
import threading, platform
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
env_info(); dev, dt = DEVICE, DTYPE

def smi_util(stop, out):
    while not stop.is_set():
        try: out.append(int(subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], text=True).split()[0]))
        except Exception: break
        time.sleep(0.2)

# ---- A
n = 8192 if CUDA else 1024
a, b = torch.randn(n, n, device=dev, dtype=dt), torch.randn(n, n, device=dev, dtype=dt)
PEAK = 2 * n**3 / (med(bench(lambda: a @ b, warmup=3, iters=10)) * 1e-3)
def run_for(fn, secs=3 if CUDA else 0.5):
    util, stop = [], threading.Event(); th = threading.Thread(target=smi_util, args=(stop, util)); th.start() if CUDA else None
    flops_per_call = fn.flops; n_calls = 0; t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs: fn(); n_calls += 1
    sync(); wall = time.perf_counter() - t0; stop.set(); th.join() if CUDA else None
    return (np.mean(util) if util else float("nan")), flops_per_call * n_calls / wall / PEAK * 100
def good():
    a @ b
good.flops = 2 * n**3
sm = torch.randn(64, 64, device=dev, dtype=dt)
def tiny():
    for _ in range(20): sm @ sm                      # many tiny GEMMs: GPU always 'busy' with kernels, but nearly idle SMs
tiny.flops = 20 * 2 * 64**3
f32 = torch.randn(n // 2, n // 2, device=dev, dtype=torch.float32)
def fp32():
    f32 @ f32                                        # FP32 on tensor-core GPU (TF32 off by default) -> 'busy', far from peak
fp32.flops = 2 * (n // 2) ** 3
print("\n[A] same 'utilization', very different efficiency")
rows = []
for name, fn in [("big FP16 GEMM (good)", good), ("many tiny GEMMs", tiny), ("FP32 GEMM, no tensor cores", fp32)]:
    u, mfu = run_for(fn); rows.append(dict(workload=name, smi_util_pct=u, MFU_pct=mfu))
table(rows); print("  -> read smi_util for the tiny-GEMM row: the metric only says 'a kernel was resident', not 'the SMs were doing useful FLOPs'.")

# ---- B + C: serving benchmark on MiniLM
m = make_model(); V = model_cfg()["vocab"]; prompt, gen = (64, 16) if QUICK else (512, 64)
def one_round(conc):
    """conc requests served as one static batch (simplest honest serving model). returns (ttft_ms, tpot_ms)"""
    ids = rand_ids(conc, prompt, V); c = m.new_cache(conc, prompt + gen + 1)
    sync(); t0 = time.perf_counter(); m(ids, c, 0); sync(); ttft = (time.perf_counter() - t0) * 1e3
    tok = rand_ids(conc, 1, V); sync(); t1 = time.perf_counter()
    for i in range(gen): m(tok, c, prompt + i)
    sync(); return ttft, (time.perf_counter() - t1) * 1e3 / gen
t = time.perf_counter(); first = one_round(1); cold_s = time.perf_counter() - t
print(f"\n[B] FIRST call (cold: allocator, cuBLAS init, lazy kernels): TTFT {first[0]:.1f} ms  vs warm below -> if you do not discard warm-up you benchmark initialisation")
for _ in range(2): one_round(1)
res = []; SLO_TTFT, SLO_TPOT = None, None
for conc in ([1, 2, 4, 8] if QUICK else [1, 2, 4, 8, 16, 32]):
    samples = [one_round(conc) for _ in range(8)]; ttf = [s[0] for s in samples]; tpo = [s[1] for s in samples]
    res.append(dict(conc=conc, ttft_p50=pct(ttf, 50), ttft_p95=pct(ttf, 95), ttft_p99=pct(ttf, 99), tpot_p50=pct(tpo, 50), tpot_p95=pct(tpo, 95), tok_per_s=conc / np.mean(tpo) * 1e3))
SLO_TPOT = res[0]["tpot_p50"] * 2.0; SLO_TTFT = res[0]["ttft_p50"] * 3.0       # example SLO: 2x single-user TPOT, 3x single-user TTFT. EDIT.
for r in res:
    ok = r["ttft_p95"] <= SLO_TTFT and r["tpot_p95"] <= SLO_TPOT; r["meets_SLO"] = ok; r["goodput_tok_s"] = r["tok_per_s"] if ok else 0.0
print(f"\n[C] concurrency sweep; SLO: p95 TTFT <= {SLO_TTFT:.0f} ms and p95 TPOT <= {SLO_TPOT:.1f} ms"); table(res); save_csv("d2_bench_goodput.csv", res)
meta = dict(gpu=torch.cuda.get_device_name(0) if CUDA else "cpu", torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(), dtype=str(DTYPE), prompt=prompt, gen=gen, iters=8)
print("benchmark metadata to record with the numbers:", json.dumps(meta))
best_tp = max(r["tok_per_s"] for r in res); best_gp = max(r["goodput_tok_s"] for r in res)
print(f"max raw throughput {best_tp:.0f} tok/s vs max goodput {best_gp:.0f} tok/s -> the load you should plan capacity around is the GOODPUT point, not the throughput peak.")
fig, ax = plt.subplots(figsize=(6, 4)); ax.plot([r["conc"] for r in res], [r["tok_per_s"] for r in res], "o-", label="throughput"); ax.plot([r["conc"] for r in res], [r["goodput_tok_s"] for r in res], "s--", label="goodput (meets SLO)")
ax.set(xscale="log", xlabel="concurrency", ylabel="tokens/s"); ax.legend(); plot_save(fig, "d2_goodput.png")
