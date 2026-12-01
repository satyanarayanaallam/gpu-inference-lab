"""Run every experiment in order (order matters: later sims read CSVs written by earlier scripts).
Usage:  python run_all.py            # all days
        python run_all.py 2          # only day 2
        python run_all.py d1_q3      # scripts whose name starts with this"""
import subprocess, sys, glob, os, time
here = os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
order = ["d1_q1_q2_serving_sweep", "d1_q1_scheduler_sim", "d1_q3_quantization", "d1_q4_tp_scaling", "d1_q5_cost_and_burst",
         "d2_q1_roofline", "d2_q2_decode_bandwidth", "d2_q3_launch_overhead", "d2_q4_long_context_attention", "d2_q5_utilization_vs_mfu",
         "d3_q1_moe_imbalance", "d3_q2_scaling_model", "d3_q3_disaggregation_sim", "d3_q4_checkpointing", "d3_q5_fleet_cost"]
arg = sys.argv[1] if len(sys.argv) > 1 else ""
sel = [s for s in order if (not arg) or s.startswith(arg) or s.startswith(f"d{arg}_")]
failed = []
for s in sel:
    print(f"\n{'='*20} {s} {'='*20}", flush=True); t = time.time()
    if subprocess.run([sys.executable, s + ".py"]).returncode: failed.append(s)
    print(f"[{s}: {time.time()-t:.0f}s]")
print("\nFAILED:" if failed else "\nAll experiments finished.", failed or "")
