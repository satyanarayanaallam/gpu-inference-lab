"""Day 1 Q3 - INT8 quantization: where does the 2% come from and which cheap fixes recover it?
Part A  error of per-tensor / per-channel / per-group weight quant on a layer WITH outlier channels (like real LLMs).
Part B  activation-quant calibration: generic vs representative calibration data, abs-max vs percentile clipping.
Part C  'keep sensitive layers in FP16': quantize a whole MiniLM layer-by-layer, see which layers hurt logits most.
Part D  real INT8 tensor-core GEMM (torch._int_mm) vs FP16 matmul - the throughput side of the trade (GPU only).
NOTE: MiniLM has random weights, so Part C shows the METHOD (per-layer sensitivity sweep), not real-model numbers.
For real numbers swap in a HF model (see the commented hook at the bottom)."""
from common import *
torch.manual_seed(0); env_info()
dev = DEVICE; D = 512 if QUICK else 4096

def q_sym(w, scheme, group=128):
    """fake-quant (quantize->dequantize) weight to int8. w: [out,in]"""
    if scheme == "tensor":  s = w.abs().max() / 127
    elif scheme == "channel": s = w.abs().amax(1, keepdim=True) / 127
    elif scheme == "group":
        o, i = w.shape; wg = w.view(o, i // group, group); s = wg.abs().amax(2, keepdim=True) / 127
        return (torch.round(wg / s).clamp(-127, 127) * s).view(o, i)
    return torch.round(w / s).clamp(-127, 127) * s

def rel_err(y, y0): return ((y - y0).norm() / y0.norm()).item()

# ---- Part A: weights with a few outlier input channels / output rows
W = torch.randn(D, D, device=dev) * 0.02
W[:, torch.randperm(D)[:4]] *= 30            # outlier input channels (activation-aligned outliers in real LLMs)
W[torch.randperm(D)[:8], :] *= 6             # outlier output rows
X = torch.randn(256, D, device=dev); Y0 = X @ W.T
print("\n[A] weight-only INT8, relative output error (lower is better)")
for sch in ["tensor", "channel", "group"]: print(f"  per-{sch:8s}: {rel_err(X @ q_sym(W, sch).T, Y0):.5f}")

# ---- Part B: activation quantization + calibration quality
def q_act(x, scale): return torch.round(x / scale).clamp(-127, 127) * scale
def heavy(n): return torch.randn(n, D, device=dev) * (1 + 9 * (torch.rand(n, D, device=dev) > 0.995))   # production-like: rare big values
generic, prod_calib, test = torch.randn(512, D, device=dev), heavy(512), heavy(256)
Wq = q_sym(W, "channel"); Yt = test @ W.T
print("\n[B] W8A8 per-tensor activation quant on production-like test data (heavy tails)")
for name, cal, how in [("generic calib, absmax", generic, "max"), ("representative calib, absmax", prod_calib, "max"),
                       ("representative calib, 99.9th pct clip", prod_calib, "p")]:
    s = (cal.abs().max() if how == "max" else torch.quantile(cal.abs().flatten()[:2_000_000].float(), 0.999)) / 127
    print(f"  {name:40s}: {rel_err(q_act(test, s) @ Wq.T, Yt):.5f}")
print(f"  {'weight-only (FP16 activations)':40s}: {rel_err(test @ Wq.T, Yt):.5f}   <- no activation error at all")

# ---- Part C: per-layer sensitivity sweep on MiniLM (INT4 so the effect is visible on a random-weight toy model)
def q_bits(w, bits):
    qm = 2 ** (bits - 1) - 1; s = w.abs().amax(1, keepdim=True) / qm; return torch.round(w / s).clamp(-qm, qm) * s
m = make_model(); V = model_cfg()["vocab"]; ids = rand_ids(8, 64 if QUICK else 256, V); c = m.new_cache(8, ids.shape[1] + 1)
@torch.no_grad()
def logits(): return m(ids, c, 0).float()
def kl(p, q): return F.kl_div(F.log_softmax(q, -1), F.log_softmax(p, -1), log_target=True, reduction="batchmean").item()
ref = logits(); ref_top = ref.argmax(-1)
lins = [(n, mod) for n, mod in m.named_modules() if isinstance(mod, nn.Linear)]; orig = {n: mod.weight.data.clone() for n, mod in lins}
def set_q(names, bits):
    for n, mod in lins: mod.weight.data = q_bits(orig[n].float(), bits).to(orig[n].dtype) if n in names else orig[n]
rows = []
for n, _ in lins:
    set_q({n}, 4); out = logits(); rows.append(dict(layer=n, kl=kl(ref, out), top1_agree=(out.argmax(-1) == ref_top).float().mean().item()))
rows.sort(key=lambda r: -r["kl"]); print("\n[C] quantize ONE linear at a time to INT4 per-channel -> logit KL vs FP. Most sensitive layers:"); table(rows[:6])
for label, names in [("all linears INT4", {n for n, _ in lins}), ("all INT4 except lm_head kept FP16", {n for n, _ in lins if n != "head"})]:
    set_q(names, 4); out = logits(); print(f"  {label:36s}: KL={kl(ref,out):.5f}  top1 agree={(out.argmax(-1)==ref_top).float().mean():.3f}")
set_q(set(), 4)
print("  METHOD: rank layers by damage, keep the worst few (usually embeddings / lm_head / first+last blocks) in higher precision, re-measure.")

# ---- Part D: real INT8 GEMM vs FP16 (needs a GPU with int8 tensor cores: T4 / Turing+)
if CUDA:
    M, K, N = 4096, 4096, 4096
    a16, b16 = torch.randn(M, K, device=dev, dtype=torch.float16), torch.randn(K, N, device=dev, dtype=torch.float16)
    a8, b8 = torch.randint(-127, 127, (M, K), device=dev, dtype=torch.int8), torch.randint(-127, 127, (K, N), device=dev, dtype=torch.int8)
    t16 = med(bench(lambda: a16 @ b16)); print(f"\n[D] FP16 GEMM {M}x{K}x{N}: {t16:.2f} ms = {2*M*K*N/t16/1e9:.1f} TFLOPS")
    try:
        t8 = med(bench(lambda: torch._int_mm(a8, b8))); print(f"    INT8 GEMM            : {t8:.2f} ms = {2*M*K*N/t8/1e9:.1f} TOPS  -> speedup x{t16/t8:.2f}")
    except Exception as e: print("    torch._int_mm unavailable here:", str(e)[:100])
    # decode is bandwidth-bound: weight-only INT8 halves bytes read per token. Emulate with M=1 GEMV on int8 weights dequantized on the fly:
    x = torch.randn(1, K, device=dev, dtype=torch.float16); w8 = torch.randint(-127, 127, (N, K), device=dev, dtype=torch.int8); sc = torch.rand(N, 1, device=dev, dtype=torch.float16)
    w16 = (w8.half() * sc)
    tg16 = med(bench(lambda: x @ w16.T)); tg8 = med(bench(lambda: x @ (w8.half() * sc).T))
    print(f"    decode-shaped GEMV: fp16 {tg16*1e3:.0f} us | naive int8->fp16 dequant then matmul {tg8*1e3:.0f} us (naive dequant is SLOWER: it re-reads+re-writes the weights.")
    print("    Real speedups need a fused dequant kernel - that is exactly why you use AWQ/GPTQ/bitsandbytes/TensorRT-LLM kernels instead of hand-rolled dequant.)")
else: print("\n[D] skipped (needs GPU)")

# ---- HOOK for a real model (uncomment on Kaggle with internet on):
# from transformers import AutoModelForCausalLM, AutoTokenizer
# name="Qwen/Qwen2.5-0.5B"; tok=AutoTokenizer.from_pretrained(name); hf=AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).cuda()
# -> compute perplexity on ~50 prompts of YOUR task mix, then repeat after replacing each nn.Linear.weight with q_sym(...); compare per-slice scores.
