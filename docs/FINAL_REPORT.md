# Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference

Harsh Kapoor, Ashlin K. Sunil · IIIT Hyderabad · Advanced Memory Circuits and Systems

Markdown version of [`FINAL_PAPER.pdf`](FINAL_PAPER.pdf). Figures are in [`figures/`](figures/); every number
comes from a script in [`../analysis/`](../analysis/) or [`../scripts/`](../scripts/) (commands at the end).

## Abstract

Long-context LLM decoding is limited by memory traffic: every token re-reads all weights and the whole KV cache.
We ask which option buys the most decode throughput per mm² of added silicon at a perplexity cost of at most 1%:
on-chip SRAM, more HBM stacks, or KV-cache compression. Our analytical model, `kvroofline`, prices 14,976
designs, and three closed-form laws (an SRAM ceiling, a byte-level Amdahl law and an HBM/compression switch
point) reproduce the sweep within 0.4% median error. The model predicts H100 compression speedups within 3.0%,
and Apple M5 decode time within 4.6% on unseen models and 6.1% for our sparse-attention kernels. Measured
perplexity on five models shows INT8 KV is safe and INT4 borderline. For LLaMA-3.1-8B on H100 the best option
shifts with context: more HBM at 8k (1.7–1.9×), compression at 128k (4.8–6.2× with no added area), and both at
512k (14–17×). Extra SRAM never gives more than 1.05×.

## 1. Introduction

Each decode step generates one token per sequence and must read every weight plus every sequence's whole KV
cache. At 128k tokens one LLaMA-3.1-8B sequence carries 17.2 GB of BF16 KV, more than the weights, and an 80 GB
H100 holds only three such sequences. Three families of fix exist (on-chip SRAM, more HBM, KV compression by
quantisation or token eviction); they cost different things and are usually studied separately. This work puts
them on one scale.

**Contributions**

1. `kvroofline`: a tested (42 unit tests) two-group roofline model of a decode step with four roofs,
   compression and index overheads, SRAM hit rate, MoE and MLA, memory-capacity limits, and sourced area/energy.
2. Three closed-form laws that reproduce the 14,976-design sweep.
3. Validation on an H100 and an Apple M5, including our own sparse-attention (Quest) kernels predicted before timing.
4. Per-model measured quality with confidence intervals on five open models.
5. A quality-gated design-space exploration over three context regimes and four large models, with a robustness study.

## 2. Motivation

- **Decode is memory-bound.** On an H100 (989 TFLOP/s BF16, 3.35 TB/s) decode attention runs at 1–15 FLOP/byte
  against a ridge of 295 ([fig_roofline](figures/fig_roofline.png)).
- **The KV cache grows with context.** For LLaMA-3.1-8B at batch 8 the KV cache is 36% of traffic at 8k, 77% at
  128k and 82% at 512k, and it uses up the capacity that batching needs.
- **The design question.** Which of SRAM, HBM or compression, at which context length? That needs a model that
  can price hardware that does not exist, checked on hardware that does.

## 3. Preliminaries

- Roofline: `P = min(P_peak, BW·AI)`; H100 ridge ≈ 295 FLOP/B (tensor cores), ≈ 20 (FP32 CUDA cores).
- Linear layers: `AI = 2B/b_w`, grows with batch. Attention: `AI = 2g/b` with `g = H_q/H_kv`, independent of
  context and batch (1 for MHA, 4 for LLaMA-3.1-8B, ~242 for DeepSeek-V2 MLA).
- Crossover context where KV traffic equals weight traffic: `S* = W·b_w / (B·2·L·H_kv·d_k·b_elem)`. At B = 8:
  14.3k (LLaMA-3.1-8B), 31k (Qwen-2.5-7B), 53k (LLaMA-3-70B), 72k (DeepSeek-V2-Lite).
- Compression knobs: group quantisation (`b_elem = bits/8 + 4/G`, newest 128 tokens in BF16), StreamingLLM
  (sink + recent window), Quest (top-k pages by a min/max key index; the index is read for all tokens).
- **Problem.** Maximise tokens/s over the BF16 baseline per mm² of added area, subject to ΔPPL ≤ 1% and the
  memory capacity; report how the answer changes with context. Energy is a secondary, model-only axis.

## 4. The kvroofline model

Each step is split into a linear group (weights, shared by the batch) and an attention group (KV, per sequence),
each timed on its slowest roof (tensor cores, CUDA cores, HBM, SRAM):

```
t = T_w + B·τ_kv + t_comm + t_fixed          tokens/s = B / t
```

| Term | Meaning |
|---|---|
| `T_w` | time to read the weights |
| `B·τ_kv` | time to read the KV cache: per sequence × batch |
| `t_comm` | all-reduces between GPUs (tensor parallel) |
| `t_fixed` | per-step launch overhead |

Also modelled: MoE expert touch, MLA under tensor parallelism, dequantisation (6 FLOP/element) and softmax on CUDA
cores, the Quest page index, a pinned-SRAM hit rate (hits ≤ pinned bytes) and the largest batch that fits
(`B = min(8, B_max)`).

**Area and energy** (published sources): SRAM 3.9 MB/mm² (263 mm² per GB), energy 0.10 + 0.02√C pJ/bit (CACTI);
HBM3 stack 69 mm² (PHY + half the package); HBM3/3e 3.9/3.5 pJ/bit.

**Design space.** SRAM 0–1024 MB (pinned to KV or weights) × 0–2 extra HBM stacks × KV precision (BF16, INT8,
INT4/INT2 with G = 32/64/128) × eviction (none, StreamingLLM-4k, Quest-4k, Quest-16k), in three regimes:
A = 8k, B = 128k, C = 512k (two GPUs). Models: LLaMA-3.1-8B, Qwen-2.5-7B, DeepSeek-V2-Lite, LLaMA-3-70B
(8 GPUs). 14,976 designs; seconds on a laptop.

**Quality gate.** ΔPPL ≤ 1% from a lookup table: the original table (`data/quality_table.csv`, model-agnostic)
and our measurements (`data/quality_table_v2.csv`). A *strict* policy accepts only in-model, in-window rows
within one octave of the query context.

## 5. Closed-form laws

| Law | Formula | Check |
|---|---|---|
| L1 SRAM ceiling | `S ≤ 1 / (1 − C·η_lin / (η_min·W))` | 0 of 31,680 SRAM rows exceed it; largest SRAM gain anywhere 1.18× (ceiling 1.33× for that row); 1 GB next to 15 GB of weights caps at ≈ 1.07× |
| L2 Byte-Amdahl | `S = β / ((1−κ) + κβ/r)` | median error 0.07% over 3,168 rows, 98% within 1%; all outliers are CUDA-core-bound |
| L3 Regime switch | compression beats +k of n stacks once `κ > κ_c = k / ((n+k)(1−1/r))`; `S_sw = S*_t·κ_c/(1−κ_c)` | INT4 g64 vs +2 stacks: κ_c = 0.40, switch at 9.7k tokens vs 9.6k from the engine; median error 0.4% (max 4.4%) over 128 cases |

κ = KV share of step time, r = KV-byte reduction, β = batch growth. Figures:
[L1](figures/fig_laws_sram.pdf), [L2](figures/fig_laws_amdahl.pdf), [L3](figures/fig_laws_switch.pdf).

## 6. Validation

**NVIDIA H100**

| Check | Points | Error |
|---|---|---|
| HBM bytes per step vs Nsight Compute | 18 | 3.3% MAPE (1.2% with a 0.86 GB/step overhead term) — [fig](figures/fig_val_hbm.pdf) |
| Decode time, held out | 29 | 12.9% (one efficiency, η = 0.60); 11.5% split (0.76 linear / 0.42 attention) — [fig](figures/fig_val_tpot.pdf) |
| KV-quantisation speedup vs vLLM (1.27–2.05×) | 7 pairs | **3.0%** — [fig](figures/fig_comp_validation.pdf) |
| FLOPs, weight and KV bytes vs LLM-Viewer equations | dense models | within 0.07% |

**Apple M5** (153 GB/s; Qwen2.5-0.5B/1.5B/3B, SmolLM2-1.7B, TinyLlama-1.1B; S = 512–64k, B = 1–8; 104 points).
Errors are leave-one-model-out ([fig](figures/fig_m5_tpot.pdf)):

| Tier | Calibration | Params | MAPE |
|---|---|---|---|
| T0 | datasheet roofline | 0 | 35.9% |
| T1 | micro-benchmark efficiencies + per-layer overhead | 1 | 11.1% |
| T2 | one efficiency + overhead | 2 | 15.4% |
| T3 | split efficiencies + overhead | 3 | 12.1% |
| T1s | per-shape attention micro-benchmark + overhead | 1 | **4.6%** |

- Decode time is linear in context (median R² = 0.9996); attention reaches only 36–80% of peak bandwidth,
  depending on head shape, and a short micro-benchmark predicts it ([fig](figures/fig_m5_decomp.pdf)).
- `[B,1,H]` activations re-read weights per sequence: 3.7× slower at batch 8 ([fig](figures/fig_m5_layout.pdf)).
- The crossover S* is predicted within 7.4% (median).

**Sparse-attention kernels.** Our Quest-style kernels (40 points, 1k/4k budgets, S up to 64k) are up to 3.4×
faster than dense decode. Decode time is predicted within 9.6%, and within **6.1%** when gathered pages are
charged at the measured gather bandwidth. The speedup ratio is off by 17%: page gathers are the main remaining
model error ([fig](figures/fig_m5_quest.pdf)).

## 7. Measured quality

Five settings (Qwen2.5-0.5B/1.5B and SmolLM2-1.7B on PG-19 at 4k; Qwen2.5-1.5B and TinyLlama-1.1B on WikiText-2
at 2k), 60 rows, KV fake-quantised inside attention, paired bootstrap 95% CIs. PASS if the upper bound ≤ 1%,
FAIL if the lower bound > 1%, else UNRESOLVED ([fig](figures/fig_quality_v2.pdf)).

| KV setting | ΔPPL | PASS / UNRESOLVED / FAIL |
|---|---|---|
| INT8, G = 64 or 128 | −0.01 to +0.11% | 5 / 0 / 0 |
| INT4, G = 64 | +0.70 to +1.77% | 1 / 2 / 2 |
| INT4, G = 128 | +1.1 to +2.5% | mostly FAIL |
| StreamingLLM-1k | +1.5 to +3.5% | 0 / 1 / 4 |
| Quest-1k | +0.3 to +17% (wide CI) | 3 / 2 / 0 |
| INT8 + Quest-1k | | 2 / 2 / 0 |
| FP8 (per-tensor) | +0.3% (TinyLlama) to +98% (Qwen) | fails on Qwen |

INT8 is safe everywhere; INT4 is borderline and must be checked per model; per-tensor FP8 fails on Qwen's
outlier channels. Quest-16k at 128k is not measured.

## 8. Design-space results

At B = 8 the 8k regime is weight-dominated (KV 10–36% of bytes) and 128k is KV-dominated (65–79%)
([fig](figures/fig_crossover.pdf)).

**Headline options, LLaMA-3.1-8B on H100** (512k on two GPUs; Quest-16k at 128k/512k; `results/report/headline_configs.csv`):

| Context | Option | B | Speedup | +mm² | Quality |
|---|---|---|---|---|---|
| 8k | +1 GB SRAM | 8 | 1.05× | 263 | – |
| | +2 HBM stacks | 8 | 1.40× | 138 | – |
| | INT8 KV, +2 stacks | 8 | 1.71× | 138 | safe |
| | INT4 g64 KV, +2 stacks | 8 | 1.89× | 138 | borderline |
| 128k | +1 GB SRAM | 3 | 1.02× | 263 | – |
| | +2 HBM stacks | 4 | 1.48× | 138 | – |
| | INT8 KV + Quest-16k | 6 | **4.77×** | 0 | safe* |
| | INT4 g64 KV + Quest-16k | 8 | **6.23×** | 0 | borderline* |
| | INT8 KV + Quest-16k, +2 stacks | 8 | 7.71× | 138 | safe* |
| | INT4 g64 KV + Quest-16k, +2 stacks | 8 | 8.72× | 138 | borderline* |
| 512k | +1 GB SRAM | 1 | 1.02× | 263 | – |
| | +2 HBM stacks | 2 | 1.54× | 138 | – |
| | INT8 KV + Quest-16k | 3 | 7.87× | 0 | safe* |
| | INT4 g64 KV + Quest-16k | 6 | 11.15× | 0 | borderline* |
| | INT8 KV + Quest-16k, +2 stacks | 5 | **13.62×** | 138 | safe* |
| | INT4 g64 KV + Quest-16k, +2 stacks | 8 | **16.96×** | 138 | borderline* |

\* Quest-16k quality at this context is not measured. Best per lever family: [fig](figures/fig_family_speedup.pdf).

- **8k (weights dominate, 64% of bytes):** one HBM stack gives 2.9·10⁻³ speedup per mm², 17× more than SRAM.
- **128k (KV dominates, 77%; BF16 fits B = 3):** compression removes both walls at zero area; then weights are the
  wall again and +2 stacks lift the gain to 7.7–8.7×.
- **512k (capacity is the wall; one sequence needs 68.7 GB):** compress, then add HBM; hardware alone peaks at 1.54×.

**Worked example (128k, one H100).** BF16: 3 sequences fit; a step reads 15.0 GB of weights + 51.5 GB of KV for 3
tokens = **22.2 GB per token** (91 tokens/s). INT4 g64 + Quest-16k: 11 fit, the sweep runs 8; a step reads
15.0 GB of weights + 4.9 GB of KV + 8.6 GB of page index for 8 tokens = **3.6 GB per token** (567 tokens/s):
6.2×. In L2 terms κ = 0.77, r = 10.2, β = 8/3. The page index is now the largest KV-side stream.

**Iso-area and other models.** Co-design wins at every area budget, and the first 69 mm² should buy an HBM stack
([fig](figures/fig_iso_area.pdf)). Compression > HBM ≫ SRAM at long context holds on all four models, with
smaller gains at 128k for models that are not capacity-limited: 3.8× (Qwen-2.5-7B), 2.7× (DeepSeek-V2-Lite),
2.6× (LLaMA-3-70B) ([fig](figures/fig_cross_model.pdf)).

**Mechanisms**

- *SRAM after eviction:* 0.5–1 GB can hold the whole KV working set, but the step becomes weight-bound: +1–4%.
- *CUDA-core ceiling:* attention becomes CUDA-bound only when dequantisation exceeds ≈ 11.2 FLOP/element (INT4
  g64, H100); standard kernels (6) stay memory-bound.
- *Speedup decomposition:* 6.22 = 3.31 (fixed batch) × 1.88 (batch growth) at 128k; batch growth is 35% of the
  log-gain at 128k and 30–50% at 512k.
- *Co-design:* the (speedup, area, energy) Pareto hypervolume of combined designs is 33–184% larger than
  hardware-only and compression-only fronts together (three models, three regimes).

## 9. Sensitivity and robustness

No cost or behaviour constant changes the zero-area winner in any regime, and SRAM on the BF16 baseline never
exceeds 1.08× under any perturbation. The drivers move magnitudes ([fig](figures/fig_sensitivity.pdf)):

| Driver | 8k | 128k | 512k |
|---|---|---|---|
| Default | 1.36× | 6.23× | 11.15× |
| Gate 0.5% | 1.36× | 2.70× | 2.14× |
| Quality deltas ×1.5 | 1.36× | 6.23× | 2.14× |
| Strict evidence | 1.36× | 6.23× | 1.00× |
| Batch cap 4 / 16 | 1.19 / 1.63× | 4.08 / 7.27× | 9.47 / 11.15× |
| Split calibration | 1.58× | 7.31× | 12.08× |

Under strict evidence the other three models fall back to hardware only ([fig](figures/fig_strict.pdf)).
Uncapped, INT4 + Quest fits B = 11 at 128k and reaches 7.26× ([fig](figures/fig_batch_cap.pdf)). Correcting the
SRAM hit-rate model (hits ≤ pinned bytes) left every ranking unchanged.

## 10. Discussion and limitations

**Takeaways**

1. The best option depends on context; L3 gives the switch point (≈ 10k tokens at batch 8): buy bandwidth below
   it, compress above it.
2. SRAM is the least area-efficient lever: ≤ 1.05× for 263 mm², 17–66× less speedup per mm² than an HBM stack.
3. Compression gains are partly capacity gains; once KV shrinks, weights are the wall and HBM regains value.
4. INT8 is the safe default; INT4 needs per-model checks.
5. Rankings are robust; magnitudes depend on model, gate, batch cap and quality evidence.

**Limitations**

- Analytical, not cycle-accurate; page-gather cost is not charged in the sweep (17% Quest speedup-ratio error).
- Quality measured on ≤ 3B models at 2–4k tokens; 128k/512k quality (and Quest-16k) is extrapolated.
- H100 data audited, not re-measured (`data/DATA_AUDIT.md`): energy figures are model-only; the original quality
  table is model-agnostic and partly beyond native context.
- Area and energy constants from the literature; SRAM bandwidth held fixed with capacity (favours SRAM).
- A Colab T4 run used emulated BF16 and was discarded; the notebook now uses FP16 on pre-Ampere GPUs.
- Decode only; prefill is out of scope.

## 11. Conclusion

For LLaMA-3.1-8B on H100: add HBM at 8k (1.7–1.9×), compress at 128k (4.8–6.2×, no added area), compress then
add HBM at 512k (14–17×), and do not add SRAM. Three closed forms explain why: SRAM is capped by the bytes it
holds, compression is Amdahl's law over bytes, and compression overtakes HBM at a computable context length.
Next steps: long-context quality on larger models, charging page gathers, and validation on more GPUs.

## Reproduction

```bash
pip install -r requirements.txt && python -m pytest -q tests
python scripts/audit_data.py
python scripts/validate.py --hbm data/hbm_bytes.csv --fit-hbm-overhead
python scripts/validate.py --meas data/measurements.csv --fit --fit-split --holdout 4
python scripts/run_dse.py --model llama3.1-8b --hw h100 --quality-csv data/quality_table.csv --calib data/calib.json
python scripts/sensitivity.py
python analysis/report_analysis.py && python analysis/closed_form.py && python analysis/headline_table.py
python analysis/m5_validation.py && python analysis/quality_v2.py
python analysis/cuda_ceiling_study.py && python analysis/frontier_schemes.py
python analysis/sram_budget_sweep.py && python analysis/hypervolume_and_validation.py
```

The README lists the full set of commands, including the measurement scripts.
