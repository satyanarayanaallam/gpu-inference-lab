"""Day 3 Q4 - checkpointing for spot training. Three real experiments:
  A) What must be saved for an EXACT resume: weights only vs +optimizer vs +RNG vs +data position vs everything -> compare to an uninterrupted run
  B) Sync vs async checkpoint: how much training time each checkpoint steals
  C) How often to checkpoint: Monte-Carlo of a job on preemptible nodes vs the sqrt(2*C*MTBF) (Young) rule
Runs on GPU or CPU (the model is tiny on purpose - correctness of resume is independent of size)."""
from common import *
import copy, threading, io, random as pyrandom
env_info(); dev = DEVICE; N_STEPS, KILL_AT = 120, 57

class Data:                                                      # a deterministic shuffled stream with a resumable position
    def __init__(s, n=4096, d=32, seed=0): g = torch.Generator().manual_seed(seed); s.X = torch.randn(n, d, generator=g); s.y = (s.X.sum(1, keepdim=True) > 0).float(); s.n = n; s.seed = seed; s.pos = 0; s.epoch = 0; s._perm()
    def _perm(s): s.perm = torch.randperm(s.n, generator=torch.Generator().manual_seed(s.seed + s.epoch))
    def next(s, bs=64):
        if s.pos + bs > s.n: s.epoch += 1; s.pos = 0; s._perm()
        i = s.perm[s.pos:s.pos + bs]; s.pos += bs; return s.X[i].to(dev), s.y[i].to(dev)
    def state(s): return dict(pos=s.pos, epoch=s.epoch)
    def load(s, st): s.pos, s.epoch = st["pos"], st["epoch"]; s._perm()

def build(seed=0):
    torch.manual_seed(seed); m = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1)).to(dev)
    return m, torch.optim.AdamW(m.parameters(), 1e-2), Data()
def train(m, opt, data, start, stop):
    m.train()
    for _ in range(start, stop):
        x, y = data.next(); loss = F.binary_cross_entropy_with_logits(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
def snapshot(m, opt, data, parts):
    s = {}
    if "w" in parts: s["model"] = copy.deepcopy(m.state_dict())
    if "opt" in parts: s["opt"] = copy.deepcopy(opt.state_dict())
    if "rng" in parts: s["rng"] = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if CUDA else None)
    if "data" in parts: s["data"] = data.state()
    return s
def final(m): return torch.cat([p.flatten() for p in m.parameters()]).detach().cpu()

# ---- A: reference run, then "crash at KILL_AT" and resume with different subsets of state
m, opt, data = build(); torch.manual_seed(123); train(m, opt, data, 0, N_STEPS); ref = final(m)
print(f"\n[A] resume after a crash at step {KILL_AT}/{N_STEPS}: max |weight difference| vs the uninterrupted run (0.0 = exact resume)")
rows = []
for name, parts in [("weights only", {"w"}), ("+ optimizer state", {"w", "opt"}), ("+ optimizer + data position", {"w", "opt", "data"}),
                    ("+ optimizer + RNG (no data pos)", {"w", "opt", "rng"}), ("EVERYTHING (w+opt+data+RNG)", {"w", "opt", "data", "rng"})]:
    m, opt, data = build(); torch.manual_seed(123); train(m, opt, data, 0, KILL_AT); ck = snapshot(m, opt, data, parts | {"w"})        # state at crash time
    m2, opt2, data2 = build(); m2.load_state_dict(ck["model"])
    if "opt" in ck: opt2.load_state_dict(ck["opt"])
    if "data" in ck: data2.load(ck["data"])
    else: data2.pos = 0; data2.epoch = 0; data2._perm()                      # without it the loader restarts: replays already-seen samples
    if "rng" in ck: torch.set_rng_state(ck["rng"]["cpu"]); torch.cuda.set_rng_state(ck["rng"]["cuda"]) if CUDA else None
    else: torch.manual_seed(999)                                             # a fresh process has a different RNG stream (dropout masks differ)
    train(m2, opt2, data2, KILL_AT, N_STEPS); rows.append(dict(checkpoint_contains=name, max_abs_diff=(final(m2) - ref).abs().max().item(), exact=bool((final(m2) == ref).all())))
table(rows); save_csv("d3_resume_exactness.csv", rows)
print("   -> only the full state is bitwise-exact. 'Weights only' is a warm-start, NOT a resume. (On GPU, also pin deterministic kernels if you need bitwise equality.)")

# ---- B: sync vs async checkpoint overhead on a model big enough to matter
big = nn.Sequential(*[nn.Linear(2048 if CUDA else 512, 2048 if CUDA else 512) for _ in range(12 if CUDA else 4)]).to(dev); bopt = torch.optim.AdamW(big.parameters(), 1e-3)
xb = torch.randn(256 if CUDA else 32, 2048 if CUDA else 512, device=dev)
def step(): l = big(xb).pow(2).mean(); bopt.zero_grad(); l.backward(); bopt.step()
base = med(bench(step, 3, 15)); path = os.path.join(RESULTS, "ckpt_tmp.pt")
def save_sync(): torch.save({"m": big.state_dict(), "o": bopt.state_dict()}, path); sync()
def save_async():
    snap = {"m": {k: v.detach().to("cpu", non_blocking=False) for k, v in big.state_dict().items()}, "o": None}          # fast device->host copy (blocks only for the copy)
    th = threading.Thread(target=lambda: torch.save(snap, path)); th.start(); return th
t_sync = med(bench(lambda: (step(), save_sync()), 1, 5)) - base
ths = []; t_async = med(bench(lambda: (step(), ths.append(save_async())), 1, 5)) - base; [t.join() for t in ths]
print(f"\n[B] train step {base:.1f} ms | extra time per checkpoint: SYNC {t_sync:.0f} ms | ASYNC (copy to host, write in background) {t_async:.0f} ms")
print(f"    (async here saves weights only; real systems shard it per-rank and also write optimizer state - the principle is the same.)")
try: os.remove(path)
except OSError: pass

# ---- C: checkpoint interval vs lost work (Monte-Carlo)
def simulate(interval_s, C, R, mtbf, work=48 * 3600, trials=40, seed=0):
    rng = pyrandom.Random(seed); out = []
    for _ in range(trials):
        done, wall, since = 0.0, 0.0, 0.0; nxt_fail = rng.expovariate(1 / mtbf)
        while done < work:
            seg = min(interval_s - since, work - done)
            if wall + seg < nxt_fail:
                wall += seg; done += seg; since += seg
                if since >= interval_s - 1e-9 and done < work: wall += C; since = 0.0               # pay checkpoint cost
            else:                                                                                 # preempted: lose progress since last checkpoint
                wall = nxt_fail + R; done -= since; since = 0.0; nxt_fail = wall + rng.expovariate(1 / mtbf)
        out.append(wall)
    return float(np.mean(out)) / work
C, R, MTBF = 60.0, 300.0, 4 * 3600.0
young = math.sqrt(2 * C * MTBF)
res = [(iv, simulate(iv, C, R, MTBF)) for iv in [60, 120, 300, 600, young, 1800, 3600, 7200, 14400]]
print(f"\n[C] checkpoint cost C={C:.0f}s, restart R={R:.0f}s, MTBF={MTBF/3600:.0f}h  -> Young's interval sqrt(2*C*MTBF) = {young/60:.0f} min")
for iv, ov in res: print(f"    interval {iv/60:7.1f} min -> wall-clock / useful work = {ov:.3f}" + ("   <- Young" if iv == young else ""))
best = min(res, key=lambda r: r[1]); print(f"    simulated best interval ~ {best[0]/60:.0f} min. Too frequent = checkpoint tax; too rare = big rollbacks. Re-derive when MTBF or C changes (e.g. async makes C small -> checkpoint more often).")
