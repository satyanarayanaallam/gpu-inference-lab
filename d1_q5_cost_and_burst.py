"""Day 1 Q5 - bursty traffic on a GPU cluster: cold starts, spot, warm pool, cost per token.
Pure python (no GPU needed). Edit the PRICE/throughput constants to match your cloud and your measured tokens/s
(results/d1_decode_sweep.csv gives you real tokens/s for your GPU; the best row is used if present)."""
import os, csv, random, numpy as np
from common import RESULTS, table, save_csv, plot_save
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ON_DEMAND, SPOT_DISCOUNT = 1.00, 0.65            # $/GPU-hour (illustrative - EDIT) ; spot is 65% cheaper (EDIT)
TOK_PER_S = 2500.0                               # tokens/s per replica at a healthy batch size (overwritten by YOUR measurement if available)
p = os.path.join(RESULTS, "d1_decode_sweep.csv")
if os.path.exists(p): TOK_PER_S = max(float(r["tok_per_s"]) for r in csv.DictReader(open(p))); print(f"using measured peak {TOK_PER_S:.0f} tok/s/replica")
COLD_START_S, SPOT_INTERRUPT_PER_H, DRAIN_LOSS = 240, 0.08, 0.02   # node+image pull+weights load ; interruption rate/h ; fraction of work lost per interruption
TOK_PER_REQ = 300

def demand(minutes=240, seed=1):
    r = random.Random(seed); out = []
    for t in range(minutes * 60):
        base = 12                                                       # requests/s
        burst = 55 if 3600 <= t < 3900 or 9000 <= t < 9200 else 0       # two bursts
        out.append(max(0, r.gauss(base + burst, 2)))
    return np.array(out)

def run(warm, spot_frac, scale_delay=COLD_START_S, headroom=1.2, seed=1):
    d = demand(seed=seed); cap_req = TOK_PER_S / TOK_PER_REQ            # req/s per replica
    replicas = max(warm, 1); pending = []; cost = 0.0; served = late = 0.0; lost = 0.0; rng = random.Random(seed)
    for t, rate in enumerate(d):
        ready_now = sum(n for ready, n in pending if ready <= t); replicas += ready_now; pending = [(r, n) for r, n in pending if r > t]
        want = max(warm, int(np.ceil(rate * headroom / cap_req))) if t % 30 == 0 else None     # reactive autoscaler, evaluated every 30 s
        inflight = sum(n for _, n in pending)
        if want and want > replicas + inflight: pending.append((t + scale_delay, want - replicas - inflight))
        if want and want < replicas - 1 and t % 300 == 0: replicas = max(want, warm)
        if rng.random() < replicas * spot_frac * SPOT_INTERRUPT_PER_H / 3600: replicas -= 1; lost += DRAIN_LOSS * cap_req; pending.append((t + scale_delay, 1))
        cap = replicas * cap_req; ok = min(rate, cap); served += ok; late += rate - ok
        cost += replicas * ((1 - spot_frac) * ON_DEMAND + spot_frac * ON_DEMAND * (1 - SPOT_DISCOUNT)) / 3600
    toks = served * TOK_PER_REQ
    return dict(warm_pool=warm, spot_frac=spot_frac, cost_usd=cost, served_pct=100 * served / (served + late), usd_per_1M_tok=cost / toks * 1e6)

rows = [run(w, s) for w in [1, 4, 8, 12] for s in [0.0, 0.5, 0.8]]
table(rows); save_csv("d1_burst_cost.csv", rows)
print("\nREAD: served_pct < 100 = requests that hit saturated replicas during a burst (the cold-start window). Warm pool buys served_pct, spot buys $/Mtok.\n"
      "Pick the cheapest row that still meets your availability target - not the cheapest row overall.")
fig, ax = plt.subplots(figsize=(6, 4))
for s in [0.0, 0.5, 0.8]:
    q = [r for r in rows if r["spot_frac"] == s]; ax.plot([r["served_pct"] for r in q], [r["usd_per_1M_tok"] for r in q], "o-", label=f"spot {int(s*100)}%")
ax.set(xlabel="% demand served within capacity", ylabel="$ per 1M tokens", title="Warm pool x spot mix (each point = warm pool size)"); ax.legend(); plot_save(fig, "d1_burst_cost.png")
