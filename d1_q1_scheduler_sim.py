"""Day 1 Q1 - 'what breaks first as traffic grows?'  Static vs continuous batching vs chunked prefill.
Discrete-event simulation (pure python, runs anywhere). Step-time model step = a + b*batch + prefill_tokens/prefill_tps.
If results/d1_decode_sweep.csv exists (from d1_q1_q2_serving_sweep.py) a,b are fitted from YOUR GPU measurements."""
import os, random, heapq, numpy as np
from common import RESULTS, table, plot_save, save_csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

a_ms, b_ms, prefill_tps = 18.0, 0.35, 12000.0          # defaults; overwritten by measurements if present
csv_path = os.path.join(RESULTS, "d1_decode_sweep.csv")
if os.path.exists(csv_path):
    import csv; rows = list(csv.DictReader(open(csv_path)))
    B = np.array([float(r["batch"]) for r in rows]); T = np.array([float(r["tpot_ms"]) for r in rows])
    b_ms, a_ms = np.polyfit(B, T, 1); a_ms = max(a_ms, 0.1); b_ms = max(b_ms, 1e-3)
    print(f"fitted from your GPU: step = {a_ms:.2f} ms + {b_ms:.3f} ms * batch")
    pp = os.path.join(RESULTS, "d1_prefill_sweep.csv")
    if os.path.exists(pp): prefill_tps = float(list(csv.DictReader(open(pp)))[-1]["tok_per_s"])
print(f"prefill speed {prefill_tps:.0f} tok/s")

def workload(rate, n, seed=0):
    r = random.Random(seed); t = 0; out = []
    for i in range(n):
        t += r.expovariate(rate)
        out.append(dict(arr=t * 1e3, P=int(min(r.lognormvariate(6.2, .8), 6000)), O=int(min(r.lognormvariate(4.1, .6), 400))))
    return out

def simulate(reqs, mode, max_batch=48, chunk=512):
    """mode: static | continuous | chunked. Single replica. Returns per-request (ttft_ms, tpot_ms, e2e_ms)."""
    reqs = [dict(r, left=r["O"], pre=r["P"]) for r in reqs]; q = list(range(len(reqs))); clock = 0.0
    run, done, first = [], {}, {}
    while q or run:
        if not run and q and reqs[q[0]]["arr"] > clock: clock = reqs[q[0]]["arr"]
        if mode == "static":                                      # form a batch, run it to completion (head-of-line blocking)
            if not run:
                while q and len(run) < max_batch and reqs[q[0]]["arr"] <= clock: run.append(q.pop(0))
                clock += sum(reqs[i]["P"] for i in run) / prefill_tps * 1e3
                for i in run: first[i] = clock
            clock += a_ms + b_ms * len(run)
            for i in list(run):
                reqs[i]["left"] -= 1
                if reqs[i]["left"] <= 0: run.remove(i); done[i] = clock
            continue
        # continuous: admit at every iteration
        while q and len(run) < max_batch and reqs[q[0]]["arr"] <= clock: run.append(q.pop(0))
        pf = 0
        for i in run:                                              # prefill work this iteration
            if reqs[i]["pre"] > 0:
                take = reqs[i]["pre"] if mode == "continuous" else min(chunk - pf, reqs[i]["pre"])
                if take <= 0: break
                reqs[i]["pre"] -= take; pf += take
                if mode == "chunked" and pf >= chunk: break
        dec = [i for i in run if reqs[i]["pre"] == 0]
        clock += a_ms + b_ms * len(dec) + pf / prefill_tps * 1e3
        for i in dec:
            if i not in first: first[i] = clock
            else:
                reqs[i]["left"] -= 1
                if reqs[i]["left"] <= 0: run.remove(i); done[i] = clock
        if not dec and pf == 0 and not q: break
    res = []
    for i, r in enumerate(reqs):
        ttft = first[i] - r["arr"]; res.append((ttft, (done[i] - first[i]) / max(r["O"] - 1, 1), done[i] - r["arr"]))
    return np.array(res)

rows = []
dec_cost = 72 * (a_ms + b_ms * 48) / 48 / 1e3             # s of GPU time per request spent in decode (batch of 48)
pre_cost = 680 / prefill_tps                              # s per request spent in prefill (mean prompt ~680 tok)
cap = 1 / (dec_cost + pre_cost)
print(f"per-request GPU time: decode {dec_cost*1e3:.0f} ms, prefill {pre_cost*1e3:.0f} ms  -> prefill is {pre_cost/(dec_cost+pre_cost):.0%} of the work")
print(f"rough single-replica capacity ~{cap:.1f} req/s; sweeping 20%..120% of it")
for frac in [0.2, 0.4, 0.6, 0.8, 0.95, 1.1]:
    rate = round(cap * frac, 2); reqs = workload(rate, 300)
    for mode in ["static", "continuous", "chunked"]:
        r = simulate(reqs, mode); span = (max(x["arr"] for x in reqs) + r[:, 2].max()) / 1e3
        rows.append(dict(rps=rate, load=f'{int(frac*100)}%', mode=mode, ttft_p50=np.percentile(r[:, 0], 50), ttft_p99=np.percentile(r[:, 0], 99),
                         tpot_p99=np.percentile(r[:, 1], 99), e2e_p99_s=np.percentile(r[:, 2], 99) / 1e3))
table(rows); save_csv("d1_scheduler_sim.csv", rows)
print("\nHOW TO READ: find the load % where e2e_p99_s crosses your SLO (2 s) for each mode, and compare tpot_p99 of continuous vs chunked.\n"
      "Write down what YOU observe - do not trust this text over the numbers.")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for mode in ["static", "continuous", "chunked"]:
    s = [r for r in rows if r["mode"] == mode]
    ax[0].plot([r["rps"] for r in s], [r["e2e_p99_s"] for r in s], "o-", label=mode); ax[1].plot([r["rps"] for r in s], [r["tpot_p99"] for r in s], "o-", label=mode)
ax[0].axhline(2, color="k", ls=":"); ax[0].set(title="p99 end-to-end (s) vs load (1 replica)", xlabel="req/s", yscale="log"); ax[1].set(title="p99 TPOT (ms)", xlabel="req/s"); ax[0].legend()
plot_save(fig, "d1_scheduler_sim.png")
