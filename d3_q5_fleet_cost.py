"""Day 3 Q5 - heterogeneous fleet: place workloads by SLO, memory and cost PER TOKEN (not $/hour). Pure python.
The GPU table holds ROUGH public-spec-style numbers and PLACEHOLDER prices: EDIT THEM (and replace est. tokens/s by your measured values
from d1_q1_q2_serving_sweep.py) before drawing conclusions. The structure is the point: cost/token = $/hr / (tokens/s * 3600),
decode speed from the roofline (bandwidth-bound), prefill speed from FLOPS, feasibility from memory."""
from common import table, save_csv, plot_save
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

# name: mem GB, mem bandwidth GB/s, fp16 tensor TFLOPS (dense, approximate), on-demand $/h, spot $/h  <-- ALL EDITABLE PLACEHOLDERS
FLEET = {"T4":   dict(mem=16, bw=320,  tf=65,  od=0.55, spot=0.20),
         "L4":   dict(mem=24, bw=300,  tf=120, od=0.80, spot=0.30),
         "A10G": dict(mem=24, bw=600,  tf=70,  od=1.20, spot=0.45),
         "A100": dict(mem=80, bw=2000, tf=312, od=4.10, spot=1.60),
         "H100": dict(mem=80, bw=3350, tf=990, od=6.50, spot=2.60)}
MODELS = {"7B-fp16": dict(params=7e9, bytes=2), "7B-int8": dict(params=7e9, bytes=1), "13B-int8": dict(params=13e9, bytes=1), "70B-int4": dict(params=70e9, bytes=0.5)}
WORKLOADS = [dict(name="chat (latency-critical)", model="7B-int8", tpot_ms=40, spot_ok=False, batch=8, ctx=1500),
             dict(name="chat quality tier",        model="13B-int8", tpot_ms=60, spot_ok=False, batch=4, ctx=1500),
             dict(name="batch summarisation",      model="7B-int8", tpot_ms=500, spot_ok=True,  batch=4, ctx=2000),
             dict(name="offline eval / embeddings",model="7B-int8", tpot_ms=1000, spot_ok=True, batch=8, ctx=1000),
             dict(name="large model (premium)",    model="70B-int4", tpot_ms=80, spot_ok=False, batch=4,  ctx=2000)]
KV_PER_TOK = {   # bytes/token, rough; 70B assumes GQA, 7B/13B ignore it
    "7B": 0.5e6, "13B": 0.8e6, "70B": 0.33e6}

def evaluate(w, g, spec, use_spot):
    m = MODELS[w["model"]]; weights = m["params"] * m["bytes"]; kv = w["batch"] * w["ctx"] * KV_PER_TOK[w["model"].split("-")[0]]
    fit = (weights + kv) / 1e9 <= spec["mem"] * 0.9
    if not fit: return None
    step_s = (weights + kv) / (spec["bw"] * 1e9 * 0.7)                    # decode step is bandwidth-bound; ~70% achievable bandwidth
    tpot_ms = step_s * 1e3; tok_s = w["batch"] / step_s
    price = spec["spot"] if use_spot else spec["od"]
    return dict(workload=w["name"], gpu=g, spot=use_spot, fits=True, tpot_ms=tpot_ms, meets_SLO=tpot_ms <= w["tpot_ms"], tok_per_s=tok_s, usd_per_1M_tok=price / (tok_s * 3600) * 1e6)

rows = [r for w in WORKLOADS for g, s in FLEET.items() for sp in ([False, True] if w["spot_ok"] else [False]) if (r := evaluate(w, g, s, sp))]
choice = []
for w in WORKLOADS:
    ok = [r for r in rows if r["workload"] == w["name"] and r["meets_SLO"]]
    if ok: best = min(ok, key=lambda r: r["usd_per_1M_tok"]); choice.append(dict(workload=w["name"], placement=f'{best["gpu"]}{" (spot)" if best["spot"] else ""}', tpot_ms=best["tpot_ms"], usd_per_1M_tok=best["usd_per_1M_tok"]))
    else: choice.append(dict(workload=w["name"], placement="NO GPU in fleet meets SLO", tpot_ms=float("nan"), usd_per_1M_tok=float("nan")))
print("\n[all feasible options]"); table(sorted(rows, key=lambda r: (r["workload"], r["usd_per_1M_tok"])), ["workload", "gpu", "spot", "tpot_ms", "meets_SLO", "tok_per_s", "usd_per_1M_tok"])
print("\n[cheapest placement that meets each workload's SLO]"); table(choice); save_csv("d3_fleet_options.csv", rows); save_csv("d3_fleet_placement.csv", choice)
# homogeneous vs mixed: total cost to serve a traffic mix
mix = {"chat (latency-critical)": 6e9, "chat quality tier": 1e9, "batch summarisation": 4e9, "offline eval / embeddings": 3e9, "large model (premium)": 0.5e9}   # tokens/day
def cost(plan):
    return sum(mix[c["workload"]] / 1e6 * c["usd_per_1M_tok"] for c in plan if c["placement"][0] != "N")
homog = []
for w in WORKLOADS:
    ok = [r for r in rows if r["workload"] == w["name"] and r["meets_SLO"] and r["gpu"] == "A100" and not r["spot"]]
    homog.append(dict(workload=w["name"], placement="A100", usd_per_1M_tok=ok[0]["usd_per_1M_tok"] if ok else float("nan")))
print(f"\n[mix cost/day] SLO-aware heterogeneous: ${cost(choice):,.0f}   vs   all-A100 on-demand: ${cost([h for h in homog if h['usd_per_1M_tok']==h['usd_per_1M_tok']]):,.0f}")
print("MIGRATION without a big-bang rewrite: put an abstraction layer (a 'placement' config per workload + a shared serving image), shadow-run the new GPU type on 5% mirrored traffic,\n"
      "compare p95 TPOT and $/Mtok from the same table, then flip the placement entry. New GPU type = new row in FLEET, not new code.")
fig, ax = plt.subplots(figsize=(7, 4)); names = [c["workload"] for c in choice]; ax.barh(names, [c["usd_per_1M_tok"] for c in choice]); ax.set(xlabel="$ per 1M tokens (cheapest SLO-compliant placement)"); plot_save(fig, "d3_fleet.png")
