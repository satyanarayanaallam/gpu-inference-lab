# Interview Q&A practice lab — Days 1–3

Each interview answer makes **testable claims** ("decode is bandwidth-bound", "TP all-reduce dominates at small batch",
"weights-only checkpoints are not a resume"...). Each script below tests those claims with a measurement or a simulation, so you
can say *"I measured it on my GPU"* instead of *"I read it"*.

**Workflow for every question:** (1) write your prediction → (2) run the script → (3) compare to the model answer →
(4) write one sentence: *what surprised me / what would I check next*.

| Day | Q | Script | Where it runs | What it proves |
|---|---|---|---|---|
| 1 | Q1/Q2 | `d1_q1_q2_serving_sweep.py` | GPU | TTFT = prefill (grows with prompt); decode tokens/s flattens while KV memory grows; paged vs max-len concurrency |
| 1 | Q1 | `d1_q1_scheduler_sim.py` | anywhere | static vs continuous vs chunked batching; **what saturates first** (prefill vs decode) |
| 1 | Q3 | `d1_q3_quantization.py` | GPU (A–C anywhere) | per-tensor vs per-channel vs per-group, calibration data, sensitive layers, real INT8 GEMM |
| 1 | Q4 | `d1_q4_tp_scaling.py` | GPU; `torchrun` for 2 GPUs | compute shrinks 1/N, comm doesn't → TP8 plateau; real NCCL all-reduce latency |
| 1 | Q5 | `d1_q5_cost_and_burst.py` | anywhere | cold-start window vs warm pool vs spot → $/Mtok |
| 2 | Q1 | `d2_q1_roofline.py` | GPU | your GPU's roofline; which ops are memory/compute-bound |
| 2 | Q2 | `d2_q2_decode_bandwidth.py` | GPU | weight reads amortise over batch, KV reads don't |
| 2 | Q3 | `d2_q3_launch_overhead.py` | GPU | launch-bound proof (profiler busy-fraction); eager vs `torch.compile` vs CUDA Graph |
| 2 | Q4 | `d2_q4_long_context_attention.py` | GPU | naive vs FlashAttention time+memory, window recall loss, KV bytes, chunked prefill |
| 2 | Q5 | `d2_q5_utilization_vs_mfu.py` | GPU | 100% "utilisation" with ~0 MFU; warm-up; p95/p99; goodput vs throughput |
| 3 | Q1 | `d3_q1_moe_imbalance.py` | anywhere | imbalance vs network, capacity-factor drops, placement/replication, aux loss trade-off |
| 3 | Q2 | `d3_q2_scaling_model.py` | anywhere | ZeRO-3 vs 3D at 256→2048 GPUs, bubble, stragglers (model — edit constants) |
| 3 | Q3 | `d3_q3_disaggregation_sim.py` | anywhere | colocated vs chunked vs disaggregated; P:D sizing; KV-transfer cost |
| 3 | Q4 | `d3_q4_checkpointing.py` | anywhere | exact-resume state, sync vs async cost, Young's interval by simulation |
| 3 | Q5 | `d3_q5_fleet_cost.py` | anywhere | cost/token placement across a mixed fleet (**edit the placeholder prices/specs**) |

## Run it
**Local GPU:** `pip install torch matplotlib numpy` then `python run_all.py` (or `python run_all.py 2` for one day).
**Kaggle:** upload one of the `day*_kaggle.ipynb` notebooks, set Accelerator → GPU T4 ×2 (or P100), internet not required. Run top to bottom.
Outputs (CSV + PNG) land in `results/`. Run Day 1's sweep first — later simulators fit their step-time constants to *your* measurements.

## Optional real-model lab
For a guided Qwen and LongBench-E baseline on CUDA, see [REAL_MODEL_LAB.md](REAL_MODEL_LAB.md). It is separate from `run_all.py` and requires an explicit model download and a local benchmark archive.

For the local vLLM concurrency experiment, see [SERVING_LAB.md](SERVING_LAB.md).

## Honest caveats
* **Simulations and models** (`*_sim.py`, `d1_q5`, `d3_q2`, `d3_q5`, parts of `d1_q4`) test the *reasoning*, not hardware — their constants are editable defaults.
* The tiny LLM (`common.MiniLM`) has random weights: timing is realistic, accuracy numbers are not (quantisation Part C shows the *method*).
* `QUICK=1` (automatic on CPU) shrinks sizes so scripts can be smoke-tested anywhere; numbers from CPU runs are meaningless.
* Real GPU-only code paths (CUDA Graph, profiler kernel times, `torch._int_mm`, NCCL) are written defensively but were not executable in my
  CPU-only sandbox — if one errors on your GPU, send me the traceback and I'll fix it.
