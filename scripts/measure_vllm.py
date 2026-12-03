#!/usr/bin/env python3
"""Measure decode TPOT with vLLM (supports FP8 KV cache). TPOT = (t(N tokens) - t(1 token)) / (N - 1).

  python scripts/measure_vllm.py --model-id meta-llama/Llama-3.1-8B-Instruct --key llama3.1-8b \
         --hw h100 --S 32768 --B 4 --kv-dtype fp8 --out data/measurements.csv

vLLM's API changes between releases; if `LLM.generate` rejects the prompt format, adapt the two lines
marked ADAPT. Prefix caching is disabled so every sequence really reads its own KV.
Note: this measures end-to-end serving latency (scheduler + sampling included), so expect a larger
fixed overhead than the roofline predicts; scripts/validate.py --fit absorbs it in t_fixed.

Final-report fixes: records the tensor-parallel size (n_chips), the TPOT spread over repeats, peak device memory
and NVML energy (summed over all GPUs, J converted to mJ per generated token, measured over the N-token decode
minus the 1-token run so prefill energy cancels). Every run is also appended to data/raw/vllm_runs.jsonl.
Only BF16 and FP8 KV are supported by vLLM here; INT4 KV rows must come from a different backend.
"""
import argparse
import csv
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--hw", default="h100")
    ap.add_argument("--S", type=int, default=4096)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--N", type=int, default=64, help="decode tokens")
    ap.add_argument("--kv-dtype", default="auto", choices=["auto", "fp8"])
    ap.add_argument("--out", default="data/measurements.csv")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size (GPUs)")
    a = ap.parse_args()

    import json
    import random
    import statistics
    from vllm import LLM, SamplingParams

    try:
        import pynvml
        pynvml.nvmlInit()
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(a.tp)]
        energy_mj = lambda: sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in handles)  # noqa: E731
        mem_gb = lambda: max(pynvml.nvmlDeviceGetMemoryInfo(h).used for h in handles) / 1e9  # noqa: E731
    except Exception as e:  # noqa: BLE001
        print("NVML unavailable, energy/memory not recorded:", e)
        energy_mj = mem_gb = None

    llm = LLM(model=a.model_id, max_model_len=a.S + a.N + 16, kv_cache_dtype=a.kv_dtype, tensor_parallel_size=a.tp,
              enable_prefix_caching=False, gpu_memory_utilization=0.92, dtype="bfloat16")
    rng = random.Random(0)
    vocab = llm.get_tokenizer().vocab_size
    prompts = [{"prompt_token_ids": [rng.randrange(100, vocab - 100) for _ in range(a.S)]} for _ in range(a.B)]  # ADAPT

    def run(n):
        sp = SamplingParams(max_tokens=n, ignore_eos=True, temperature=0.0)
        t = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)  # ADAPT
        return time.perf_counter() - t

    def run_e(n):
        e0 = energy_mj() if energy_mj else None
        t = run(n)
        return t, (energy_mj() - e0 if energy_mj else None)

    run(2)  # warmup / graph capture
    tpots, e_toks, peak = [], [], 0.0
    for _ in range(a.repeats):
        (t1, e1), (tn, en) = run_e(1), run_e(a.N)
        tpots.append((tn - t1) / (a.N - 1) * 1e3)
        if e1 is not None:
            e_toks.append((en - e1) / ((a.N - 1) * a.B))       # mJ per generated token, prefill cancels
        if mem_gb:
            peak = max(peak, mem_gb())
    tpot = statistics.mean(tpots)
    std = statistics.pstdev(tpots)
    e_tok = statistics.mean(e_toks) if e_toks else float("nan")
    power = e_tok * 1e-3 * a.B / (tpot * 1e-3) if e_toks else float("nan")
    print(f"TPOT {tpot:.2f} +- {std:.2f} ms  ({a.B / (tpot / 1e3):.1f} tok/s)  kv={a.kv_dtype}  "
          f"{e_tok:.1f} mJ/token  (avg {power:.0f} W over {a.tp} GPU)  peak {peak:.1f} GB")

    new = not os.path.exists(a.out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "hw", "n_chips", "S", "B", "kv_bits", "group", "backend", "tpot_ms", "tpot_std_ms",
                        "peak_mem_gb", "energy_mj_per_token", "hbm_gb_per_step"])
        w.writerow([a.key, a.hw, a.tp, a.S, a.B, 8 if a.kv_dtype == "fp8" else 16, 0, "vllm", f"{tpot:.4f}",
                    f"{std:.4f}", f"{peak:.3f}" if peak else "", f"{e_tok:.3f}" if e_toks else "", ""])
    os.makedirs("data/raw", exist_ok=True)
    with open("data/raw/vllm_runs.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "args": vars(a), "tpots_ms": tpots,
                            "energy_mj_per_token": e_toks, "peak_mem_gb": peak, "avg_power_w": power}) + "\n")


if __name__ == "__main__":
    main()
