"""Day 3 Q3 - disaggregated prefill/decode: what breaks, how to size, when NOT to do it.  Discrete-event simulation, pure python.
Compares, for the SAME total GPU count:
  colocated        : every GPU does prefill + decode; a long prefill stalls that GPU's decode batch (TPOT spikes)
  colocated+chunk  : prefill split into chunks interleaved with decode steps
  disaggregated    : P prefill GPUs -> KV transfer (size/bandwidth) -> D decode GPUs with a hard KV-capacity limit (admission queue)
Cost model (edit / fit from results/*.csv of the Day 1-2 scripts): decode step = A + Bb*batch (ms); prefill speed tok/s; KV bytes/token."""
import random, heapq, os, csv, numpy as np
from common import RESULTS, table, save_csv, plot_save
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

A_MS, B_MS, PREFILL_TPS = 20.0, 0.30, 15000.0
KV_BYTES_TOK, KV_SEQ_CAP = 130e3, 64                    # bytes of KV per token; max concurrent sequences per decode GPU (memory limit)
p = os.path.join(RESULTS, "d1_decode_sweep.csv")
if os.path.exists(p):
    r = list(csv.DictReader(open(p))); Bv = np.array([float(x["batch"]) for x in r]); Tv = np.array([float(x["tpot_ms"]) for x in r]); B_MS, A_MS = np.polyfit(Bv, Tv, 1); A_MS = max(A_MS, .1); B_MS = max(B_MS, 1e-3)
    pp = os.path.join(RESULTS, "d1_prefill_sweep.csv"); PREFILL_TPS = float(list(csv.DictReader(open(pp)))[-1]["tok_per_s"]) if os.path.exists(pp) else PREFILL_TPS
    print(f"using measured: step = {A_MS:.1f}+{B_MS:.3f}*batch ms, prefill {PREFILL_TPS:.0f} tok/s")

def workload(rate, n, seed=0, plen=(6.6, 0.7), olen=(4.7, 0.6)):
    rng = random.Random(seed); t = 0; out = []
    for _ in range(n):
        t += rng.expovariate(rate); out.append(dict(arr=t * 1e3, P=int(min(rng.lognormvariate(*plen), 8000)), O=max(2, int(min(rng.lognormvariate(*olen), 500)))))
    return out

class GPU:
    """One GPU running iteration-level continuous batching. A request needs: prefill (pleft tokens) -> first token -> O-1 decode steps.
    chunk=None  : whole prompt prefilled in one iteration that STALLS the decode batch (classic colocated)
    chunk=N     : N prompt tokens ride along with each decode step (chunked prefill)"""
    def __init__(s, chunk=None): s.clock = 0.0; s.active = []; s.waitq = []; s.preq = []; s.chunk = chunk
    def load(s): return len(s.active) + len(s.waitq) + len(s.preq)
    def add_prefill(s, r): r["pleft"] = r["P"]; s.preq.append((r["arr"], r))
    def add_decode(s, r, ready): s.waitq.append((ready, r))
    def advance(s, until):
        while s.clock < until:
            s.waitq.sort(key=lambda x: x[0]); s.preq.sort(key=lambda x: x[0])
            while s.waitq and s.waitq[0][0] <= s.clock and len(s.active) < KV_SEQ_CAP: s.active.append(s.waitq.pop(0)[1])
            pre = s.preq[0][1] if s.preq and s.preq[0][0] <= s.clock and len(s.active) + 0 <= KV_SEQ_CAP else None
            if not s.active and pre is None:                                         # idle: jump to next event
                nxt = [x[0] for x in s.waitq[:1] + s.preq[:1]]
                s.clock = min(min(nxt), until) if nxt else until
                if not nxt: break
                continue
            pf_ms, dec_ms, stalled = 0.0, 0.0, False
            if pre is not None:
                take = pre["pleft"] if s.chunk is None else min(s.chunk, pre["pleft"]); pf_ms = take / PREFILL_TPS * 1e3; pre["pleft"] -= take
                stalled = s.chunk is None
            if s.active and not stalled: dec_ms = A_MS + B_MS * len(s.active)
            s.clock += max(pf_ms + dec_ms, 0.01)
            if s.active and not stalled:
                for r in list(s.active):
                    r["left"] -= 1
                    if r["left"] <= 0: r["end"] = s.clock; s.active.remove(r)
            if pre is not None and pre["pleft"] <= 0:
                s.preq.pop(0); pre["first"] = s.clock; pre["left"] = pre["O"] - 1; s.waitq.append((s.clock, pre))

def run(reqs, mode, gpus=8, P=2, xfer_gbps=25):
    reqs = [dict(r) for r in reqs]
    if mode == "disaggregated":
        pre_free = [0.0] * P; dec = [GPU() for _ in range(gpus - P)]; evs = []
        for r in reqs:                                                              # prefill pool: FIFO onto the earliest-free GPU
            i = int(np.argmin(pre_free)); fin = max(r["arr"], pre_free[i]) + r["P"] / PREFILL_TPS * 1e3; pre_free[i] = fin
            r["first"] = fin; r["left"] = r["O"] - 1                                 # prefill GPU emits the first token
            evs.append((fin + r["P"] * KV_BYTES_TOK / (xfer_gbps * 1e9) * 1e3, r))   # KV must arrive before decode can start
        for ready, r in sorted(evs, key=lambda e: e[0]):
            for g in dec: g.advance(ready)
            min(dec, key=lambda g: g.load()).add_decode(r, ready)
        for g in dec: g.advance(1e12)
    else:
        gs = [GPU(chunk=512 if mode == "colocated+chunk" else None) for _ in range(gpus)]
        for r in reqs:
            for g in gs: g.advance(r["arr"])
            min(gs, key=lambda g: g.load()).add_prefill(r)
        for g in gs: g.advance(1e12)
    ttft = np.array([r["first"] - r["arr"] for r in reqs]); tpot = np.array([(r["end"] - r["first"]) / max(r["O"] - 1, 1) for r in reqs])
    return ttft, tpot

if __name__ == "__main__":
    rows = []
    for rate in [10, 30, 50, 65]:
        reqs = workload(rate, 600)
        for mode, kw in [("colocated", {}), ("colocated+chunk", {}), ("disaggregated", dict(P=2)), ("disaggregated", dict(P=3))]:
            ttft, tpot = run(reqs, mode, **kw); tag = mode + (f" P{kw['P']}/D{8-kw['P']}" if kw else "")
            rows.append(dict(rps=rate, config=tag, ttft_p50=np.percentile(ttft, 50), ttft_p99=np.percentile(ttft, 99), tpot_p50=np.percentile(tpot, 50), tpot_p99=np.percentile(tpot, 99)))
    table(rows); save_csv("d3_disagg_sim.csv", rows)
    print("\n[sizing] 8 GPUs, 50 req/s: sweep the prefill:decode split")
    reqs = workload(50, 600); sz = []
    for P in range(1, 8):
        ttft, tpot = run(reqs, "disaggregated", P=P); sz.append(dict(prefill_gpus=P, decode_gpus=8 - P, ttft_p99=np.percentile(ttft, 99), tpot_p99=np.percentile(tpot, 99)))
    table(sz)
    print("\n[when NOT to disaggregate] small model / low traffic / slow KV link: KV transfer time per request vs prefill time")
    for xg in [100, 25, 3]: print(f"  link {xg:>3} GB/s: 2000-token prompt transfer = {2000*KV_BYTES_TOK/(xg*1e9)*1e3:6.1f} ms  vs prefill {2000/PREFILL_TPS*1e3:6.1f} ms")
    print("  low load: compare the rps=10 rows above - when pools are mostly idle, dedicated prefill/decode GPUs add transfer cost without the interference you wanted to remove.")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for cfg in sorted({r["config"] for r in rows}):
        q = [r for r in rows if r["config"] == cfg]; ax[0].plot([r["rps"] for r in q], [r["ttft_p99"] for r in q], "o-", label=cfg); ax[1].plot([r["rps"] for r in q], [r["tpot_p99"] for r in q], "o-", label=cfg)
    ax[0].set(title="TTFT p99 (ms)", xlabel="req/s", yscale="log"); ax[1].set(title="TPOT p99 (ms)", xlabel="req/s"); ax[0].legend(fontsize=7); plot_save(fig, "d3_disagg.png")
