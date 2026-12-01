"""Day 3 Q1 - MoE expert imbalance vs network bottleneck. Everything runs on one GPU (or CPU): the router and the
per-rank load arithmetic are real; the network is a cost model: all-to-all time ~ max over ranks of tokens received.
  A) skewed routing -> per-expert counts, max/mean load, router entropy
  B) capacity factor: token-drop rate vs buffer size (the quality you give up)
  C) placement: round-robin vs greedy (LPT) bin-packing of hot experts onto ranks -> max rank load (= tail latency driver)
  D) load-balancing aux loss: train the router for a few hundred steps, watch imbalance, entropy and drop rate move"""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
env_info(); dev = DEVICE; torch.manual_seed(0)
E, TOPK, D, RANKS, TOKENS = 32, 2, 256, 8, 16384

# tokens come from topic clusters with a Zipf-like popularity -> some experts get hammered (this is what real traffic looks like)
nclust = E; centers = torch.randn(nclust, D, device=dev) * 2
pop = 1 / torch.arange(1, nclust + 1, device=dev).float() ** 0.8; pop /= pop.sum()
def batch(n):
    c = torch.multinomial(pop, n, replacement=True); return centers[c] + torch.randn(n, D, device=dev)
router = nn.Linear(D, E, bias=False).to(dev)
with torch.no_grad(): router.weight.copy_(centers * 0.12 + torch.randn_like(centers) * 0.05)      # a router that has learned to follow topics

def route(x):
    p = router(x).softmax(-1); w, idx = p.topk(TOPK, -1); return p, idx
def stats(idx, p):
    cnt = torch.bincount(idx.flatten(), minlength=E).float(); mean = cnt.mean()
    ent = -(p.mean(0) * p.mean(0).clamp_min(1e-9).log()).sum().item() / math.log(E)
    return cnt, (cnt.max() / mean).item(), ent
def drop_rate(cnt, cf): cap = cf * cnt.sum() / E; return (cnt - cap).clamp_min(0).sum().item() / cnt.sum().item()
def rank_loads(cnt, assign): return torch.stack([cnt[assign == r].sum() for r in range(RANKS)])
def lpt(cnt):                                                    # greedy: biggest expert first onto least-loaded rank (max E/RANKS per rank)
    load, a, n = [0.0] * RANKS, torch.zeros(E, dtype=torch.long), [0] * RANKS
    for e in cnt.argsort(descending=True).tolist():
        r = min((r for r in range(RANKS) if n[r] < E // RANKS), key=lambda r: load[r]); a[e] = r; load[r] += cnt[e].item(); n[r] += 1
    return a.to(cnt.device)

x = batch(TOKENS); p, idx = route(x); cnt, imb, ent = stats(idx, p)
print(f"\n[A] {E} experts, top-{TOPK}, {TOKENS} tokens: max/mean load = {imb:.2f}x | router entropy (1.0 = uniform) = {ent:.2f}")
print("    per-expert counts (sorted):", cnt.sort(descending=True).values.int().tolist()[:10], "...")
print("\n[B] capacity factor -> % of token-expert assignments DROPPED")
for cf in [1.0, 1.25, 1.5, 2.0, 4.0]: print(f"    cf={cf:<4}: dropped {100*drop_rate(cnt, cf):5.1f}%   (buffer memory/network x{cf})")
rr = torch.arange(E, device=dev) % RANKS; lp = lpt(cnt)
l_rr, l_lp = rank_loads(cnt, rr), rank_loads(cnt, lp); ideal = cnt.sum() / RANKS
print(f"\n[C] per-rank tokens (ideal {ideal:.0f}):  round-robin max {l_rr.max():.0f} ({l_rr.max()/ideal:.2f}x)  |  LPT placement max {l_lp.max():.0f} ({l_lp.max()/ideal:.2f}x)")
hot = cnt.argsort(descending=True)[:2]; rep = cnt.clone(); rep[hot] /= 2                       # replicate the 2 hottest experts on 2 ranks each (traffic split)
lr_ = torch.zeros(RANKS, device=dev)
for e in rep.argsort(descending=True).tolist():
    copies = 2 if e in hot.tolist() else 1
    for _ in range(copies): r = lr_.argmin(); lr_[r] += rep[e]
print(f"    + replicate the 2 hottest experts (traffic split across 2 ranks): max rank {lr_.max():.0f} ({lr_.max()/ideal:.2f}x)   <- when ONE expert exceeds the per-rank ideal, placement alone cannot fix it")
print("    all-to-all finishes when the SLOWEST rank is done -> tail latency tracks max rank load, not the average. Placement fixes this without touching accuracy.")
print("    NOTE: if ALL ranks are slow and loads are balanced, it is the network (check bytes/rank / link bw), not imbalance. This is the diagnosis split.")

# ---- D: train router with Switch-style aux loss (E * sum(f_i * P_i)) on top of a task loss
print("\n[D] load-balancing loss (coefficient sweep)")
hist = {}
for coef in [0.0, 0.5, 2.0]:
    torch.manual_seed(1); r2 = nn.Linear(D, E, bias=False).to(dev); r2.weight.data.copy_(router.weight.data); opt = torch.optim.Adam(r2.parameters(), 3e-3)
    tgt_experts = torch.arange(E, device=dev); trace = []
    for step in range(300):
        xb = batch(2048); logits = r2(xb); pr = logits.softmax(-1); top = pr.topk(TOPK, -1).indices
        f = torch.bincount(top.flatten(), minlength=E).float() / top.numel(); P = pr.mean(0); aux = E * (f * P).sum()
        # task proxy: router should still put each token near its cluster's expert (quality signal)
        cl = (xb @ centers.T).argmax(-1); task = F.cross_entropy(logits, cl, label_smoothing=0.3)       # smoothing keeps logits bounded (otherwise the softmax saturates and aux-loss gradients vanish)
        loss = task + coef * aux; opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 49:
            with torch.no_grad(): xt = batch(8192); pt = r2(xt).softmax(-1); it = pt.topk(TOPK, -1).indices; c2, im2, en2 = stats(it, pt)
            acc = (pt.argmax(-1) == (xt @ centers.T).argmax(-1)).float().mean().item(); trace.append((step + 1, im2, en2, 100 * drop_rate(c2, 1.25), acc))
    hist[coef] = trace; s, im2, en2, dr, acc = trace[-1]
    print(f"    aux coef {coef:<5}: max/mean {im2:5.2f}x | entropy {en2:.2f} | dropped@cf1.25 {dr:5.1f}% | routing-to-topic accuracy {acc:.2f}")
print("    TRADE-OFF to observe: higher coefficient flattens load but costs routing quality (accuracy). Token dropping is the LAST resort because it silently removes compute for the tokens that need it.")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
ax[0].bar(range(E), cnt.sort(descending=True).values.cpu()); ax[0].set(title="tokens per expert (sorted)", xlabel="expert rank")
ax[1].bar(["round-robin", "LPT"], [l_rr.max().item() / ideal.item(), l_lp.max().item() / ideal.item()]); ax[1].axhline(1, color="k", ls=":"); ax[1].set(title="max rank load / ideal")
for coef, tr in hist.items(): ax[2].plot([t[0] for t in tr], [t[1] for t in tr], "o-", label=f"aux={coef}")
ax[2].set(title="max/mean expert load during training", xlabel="step"); ax[2].legend(); plot_save(fig, "d3_moe.png")
