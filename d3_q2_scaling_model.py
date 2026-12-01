"""Day 3 Q2 - why MFU plateaus between 256 and 1,000 GPUs, and how to decide ZeRO-3 vs DP vs 3D parallelism.
Analytical step-time model (pure python) with the terms from the answer: compute, communication (overlapped fraction),
pipeline bubble, and stragglers (Monte-Carlo: step time = MAX over ranks). Change the constants to your cluster.
The metric that proves the real bottleneck: per-rank step-time breakdown (compute / exposed comm / bubble / wait) - printed below."""
import numpy as np
from common import table, save_csv, plot_save
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng = np.random.default_rng(0)

PARAMS = 70e9; TOK_PER_STEP = 4e6; SEQ_FLOPS = 6 * PARAMS                     # 6*N FLOPs per token (fwd+bwd)
PEAK = 312e12; KERNEL_EFF = 0.55                                               # per-GPU peak, achievable fraction in kernels (EDIT)
BW_INTRA, BW_INTER = 300e9, 25e9                                               # B/s per GPU: NVLink-ish, network (EDIT)
BYTES = 2; JITTER = 0.03                                                       # bf16 grads; per-rank step-time jitter sigma

def step_model(G, strategy, overlap=0.7, micro=16):
    comp = TOK_PER_STEP * SEQ_FLOPS / (G * PEAK * KERNEL_EFF)                  # ideal compute time/step
    if strategy == "DP (replicated)":                                          # needs full model per GPU: 70B*16B/param >> 80 GB -> infeasible, shown for comm scaling only
        comm = 2 * (G - 1) / G * PARAMS * BYTES / BW_INTER; bubble = 0; mem = PARAMS * 16 / 1e9
    elif strategy == "ZeRO-3":
        comm = 3 * (G - 1) / G * PARAMS * BYTES / BW_INTER; bubble = 0; mem = PARAMS * 16 / G / 1e9   # allgather fwd + bwd + reduce-scatter
    else:                                                                      # 3D: TP=8 inside node (NVLink), PP=8 across nodes, DP = G/64
        tp, pp = 8, 8; dp = max(G // (tp * pp), 1)
        tp_comm = 4 * (TOK_PER_STEP / G * tp) * 8192 * BYTES / BW_INTRA * 80 / pp * 0.1       # per-layer all-reduces, intra-node, small
        dp_comm = 2 * (dp - 1) / dp * (PARAMS / (tp * pp)) * BYTES / BW_INTER
        comm = tp_comm + dp_comm; bubble = comp * (pp - 1) / (micro + pp - 1); mem = PARAMS * 16 / (tp * pp) / 1e9
    exposed = comm * (1 - overlap)
    return comp, comm, exposed, bubble, mem

def straggler_factor(G, sigma=JITTER, trials=400):                             # E[max of G lognormal ranks] / E[one rank]
    return np.mean([np.exp(rng.normal(0, sigma, G)).max() for _ in range(trials)]) / np.exp(sigma**2 / 2)

rows = []
for G in [64, 256, 512, 1024, 2048]:
    for st in ["ZeRO-3", "3D parallel"]:
        comp, comm, exposed, bubble, mem = step_model(G, st); sf = straggler_factor(G)
        t = (comp + exposed + bubble) * sf; mfu = (TOK_PER_STEP * SEQ_FLOPS / (G * PEAK)) / t * 100
        rows.append(dict(GPUs=G, strategy=st, compute_s=comp, comm_total_s=comm, exposed_comm_s=exposed, bubble_s=bubble, straggler_x=sf, step_s=t, MFU_pct=mfu, mem_GB_per_gpu=mem))
table(rows, ["GPUs", "strategy", "compute_s", "exposed_comm_s", "bubble_s", "straggler_x", "step_s", "MFU_pct", "mem_GB_per_gpu"]); save_csv("d3_scaling_model.csv", rows)

print("\n[what-if at 1024 GPUs, 3D] which single fix moves MFU most?")
G = 1024; base = None
def mfu_with(**k):
    comp, comm, exposed, bubble, _ = step_model(G, "3D parallel", overlap=k.get("overlap", 0.7), micro=k.get("micro", 16)); sf = straggler_factor(G, k.get("sigma", JITTER))
    return (TOK_PER_STEP * SEQ_FLOPS / (G * PEAK)) / ((comp + exposed + bubble) * sf) * 100
for label, kw in [("baseline", {}), ("better comm/compute overlap (70%->95%)", dict(overlap=0.95)), ("more microbatches (16->64) shrinks bubble", dict(micro=64)),
                  ("fix stragglers (jitter 3%->0.5%)", dict(sigma=0.005))]: print(f"  {label:45s}: MFU {mfu_with(**kw):5.1f}%")
print("\nINTERPRET: ZeRO-3 pays ~1.5x the gradient traffic of DP over the SLOW inter-node links at every step, so exposed comm grows with scale;\n"
      "3D keeps the chatty TP traffic on NVLink and only DP gradients cross the network. Stragglers add a factor that grows ~log(G) - the 'MFU plateau' signature is\n"
      "step-time VARIANCE across ranks. Proof metric: log per-rank forward/backward/comm-wait times each step and look at (max - median)/median.")
fig, ax = plt.subplots(figsize=(6.5, 4))
for st in ["ZeRO-3", "3D parallel"]: q = [r for r in rows if r["strategy"] == st]; ax.plot([r["GPUs"] for r in q], [r["MFU_pct"] for r in q], "o-", label=st)
ax.set(xscale="log", xlabel="GPUs", ylabel="modelled MFU %", title="MFU vs scale (model)"); ax.legend(); plot_save(fig, "d3_scaling.png")
