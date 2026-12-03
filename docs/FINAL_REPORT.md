# Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference

Harsh Kapoor, Ashlin K. Sunil · IIIT Hyderabad · Advanced Memory Circuits and Systems

Markdown companion to [`FINAL_PAPER.pdf`](FINAL_PAPER.pdf) ([LaTeX source](FINAL_PAPER.tex)). Figures are in [`figures/`](figures/); every number comes from a script in [`../analysis/`](../analysis/) or [`../scripts/`](../scripts/) (reproduction commands at the end).

---

## Abstract

Long-context LLM decoding is bottlenecked by memory traffic rather than arithmetic: every generated token re-reads all model weights and the entire KV cache. We place three competing remedies—more on-chip SRAM, additional HBM stacks, and KV-cache compression—on a single area-normalised, quality-gated (`ΔPPL ≤ 1%`) scale using our analytical roofline model, `kvroofline`. Validated against NVIDIA H100 counters, vLLM speedups, and Apple M5 measurements (including custom Quest sparse-attention kernels), the model evaluates 12,672 designs and yields three closed-form laws that predict the sweep within 0.4% median error. The optimal architectural choice shifts sharply with context: add HBM bandwidth at 8k tokens (`1.71–1.89×`), compress the KV cache at 128k (`4.77–6.23×` at zero added area), and combine both at 512k (`13.62–16.96×`), while extra SRAM never exceeds `1.05×`.

---

## 1. Introduction

### 1.1 What We Are Doing and Why

Serving a large language model (LLM) splits into two sharply different phases. During **prefill**, the prompt is processed in parallel via large matrix–matrix multiplications (GEMMs) that keep GPU tensor cores busy. During autoregressive **decode**, each step emits just one token per active sequence: linear projections collapse into matrix–vector products (GEMVs), and self-attention must stream every key and value vector accumulated across the entire conversation history just to produce a single output vector per head.

As context lengths grow from thousands to hundreds of thousands of tokens, this decode step hits a dual memory wall:

- **Bandwidth wall:** Every generated token requires reading gigabytes of weights and KV-cache state from off-chip High Bandwidth Memory (HBM) while doing very little arithmetic per byte.
- **Capacity wall:** The KV cache scales linearly with batch size and context length. For LLaMA-3.1-8B in BF16, a single 128k-token sequence occupies `17.2 GB`—exceeding the `15.0 GB` of model weights—so an 80 GB NVIDIA H100 fits at most `B = 3` concurrent sequences.

![Problem overview](figures/png/fig_overview.png)
*Figure 1 (`fig_overview.pdf`): Decode reads both shared weights and per-sequence KV caches from HBM while leaving compute largely idle. We evaluate three architectural and algorithmic levers on a unified tokens/s-per-mm² and `ΔPPL ≤ 1%` scale.*

Three families of solutions compete to break this bottleneck, yet they are rarely compared on equal terms (Fig. 1):

1. **More on-chip SRAM:** Larger scratchpads or L2 caches keep hot data on die, saving off-chip HBM traffic, but cost substantial silicon die area (`263 mm²/GB` at 5 nm) and add zero off-chip capacity.
2. **More HBM stacks:** Adding HBM stacks widens the memory pipe and expands capacity simultaneously (`69 mm²/stack` including PHY and CoWoS interposer share), without touching model accuracy.
3. **KV-cache compression:** Quantising cached keys and values (INT8, INT4, FP8) or selectively evicting/gathering tokens (StreamingLLM, Quest) shrinks both traffic and footprint at `0 mm²` silicon area, at the risk of degrading perplexity.

Prior work typically studies compression on fixed GPUs or evaluates hardware changes in isolation. Answering an architect's real question—*where should the next square millimetre of silicon go, and when does zero-area software compression make hardware expansion unnecessary?*—requires one calibrated framework that prices hypothetical hardware alongside measured accuracy costs.

![kvroofline pipeline](figures/png/fig_pipeline.png)
*Figure 2 (`fig_pipeline.pdf`): End-to-end `kvroofline` workflow—inputs feed a four-roof decode engine, a 12,672-design sweep, and a `ΔPPL ≤ 1%` gate, anchored by H100 and Apple M5 validation and distilled into laws L1–L3.*

### 1.2 Methodology Overview and Contributions

Fig. 2 summarises our end-to-end pipeline:

1. **`kvroofline` analytical engine** (Sec. 3): an open, tested (42 unit tests) two-group roofline model capturing four hardware roofs, dequantisation and softmax overheads, Quest page-index traffic, capacity-capped pinned SRAM hit rates, MoE expert touch, MLA latent replication, and sourced area/energy costs.
2. **Closed-form design laws** (Sec. 4): three exact/near-exact laws—an SRAM ceiling (`L1`), a byte-level Amdahl law with batch composition (`L2`), and a compression-vs-HBM switch point (`L3`)—reproducing the full sweep within `0.4%` median error.
3. **Cross-platform empirical validation** (Sec. 5): checked against H100 Nsight Compute byte counters (`1.2–3.3%` MAPE), vLLM compression speedups (`3.0%` MAPE), LLM-Viewer equations (`< 0.07%`), and 104 Apple M5 decode points (`4.6%` leave-one-model-out MAPE) plus 40 out-of-sample custom Quest kernel timings (`6.1%` gather-aware MAPE).
4. **Uncertainty-aware quality profiling** (Sec. 6): 60 measured perplexity evaluations with paired bootstrap 95% confidence intervals across five model/dataset settings, showing INT8 is universally safe while INT4 and per-tensor FP8 are model-sensitive.
5. **Context-resolved DSE, mechanisms, and detailed verdict** (Secs. 7–9): an evaluation across four large models and three context regimes, surfacing bottleneck oscillation, traffic-cut vs batch-expansion decomposition, 3D co-design hypervolume gains (`+33–184%`), sensitivity drivers, and a detailed architectural verdict.

---

## 2. Motivation and Roofline Physics

### 2.1 Why Decode Leaves GPU Compute Idle

In the roofline model, attainable performance is `P = min(P_peak, BW · AI)`. Modern GPUs present **two** distinct compute ceilings: high-throughput Tensor Cores (`989 TFLOP/s` BF16, ridge `295 FLOP/B` on H100 SXM5 at `3.35 TB/s`) for GEMMs, and lower-throughput FP32 CUDA Cores (`67 TFLOP/s`, ridge `20 FLOP/B`) where softmax and dequantisation unpacking run.

- **Linear projections (QKV, O, MLP):** Weight parameters (`N·b_w` bytes) are read once per step and amortised across all `B` tokens in the batch, giving `AI_weights = 2B / b_w`. Reaching H100's `295 FLOP/B` ridge in BF16 requires `B ≈ 295`, which long-context KV memory forbids.
- **Decode attention:** Each sequence reads its own private KV cache (`4·d_k·H_q` FLOPs on `2·d_k·H_kv·b` bytes per cached token), giving an intensity independent of both context `S` and batch `B`:
  ```
  AI_attn = 2g / b,       g = H_q / H_kv
  ```

![H100 dual roofline](figures/png/fig_roofline.png)
*Figure 3 (`fig_roofline.png`): Decode attention and dequantisation (`c_deq = 6`) on the H100 dual roofline. MHA (`llama2-7b`, `1–3.6 FLOP/B`) and GQA (`llama3.1-8b`, `4–14.2 FLOP/B`; `qwen2.5-7b`, `7–24.9 FLOP/B`) sit deep on the bandwidth slope leaving >90% of tensor compute idle; MLA (`deepseek-v2`) reaches `242–860 FLOP/B` and approaches/crosses the tensor compute roof.*

### 2.2 The Weight-to-KV Crossover (`S*`)

Equating weight bytes read per step with KV bytes read gives the crossover context `S*`:

```
S* = W_read(B)·b_w / (B · 2·L·H_kv·d_k·b_elem)
```

At `B = 8` in BF16, `S*` spans a `5×` range across architectures (`14.3k` for LLaMA-3.1-8B, `30.8k` for Qwen-2.5-7B, `53.1k` for LLaMA-3-70B, and `71.9k` for DeepSeek-V2-Lite):

- **Regime A (8k tokens):** Weight-dominated across all four models (KV is `10–36%` of HBM traffic).
- **Regime B (128k tokens):** KV-dominated (`65–79%` of traffic); LLaMA-3.1-8B already hits H100's 80 GB capacity wall at `B = 3`.
- **Regime C (512k tokens, 2 GPUs for 7–16B; 8 GPUs for 70B):** Capacity-bound; one BF16 LLaMA-3.1-8B sequence requires `68.7 GB`, forcing `B = 1` even across two GPUs (`82%` KV traffic).

![Weight-to-KV crossover](figures/png/fig_crossover.png)
*Figure 4 (`fig_crossover.pdf`): KV share of total HBM bytes vs context `S` at `B = 8` (BF16). Dashed line marks the 50% crossover `S*`; grey bands mark Regimes A, B, and C.*

### 2.3 Compression Knobs and Problem Statement

- **Group quantisation:** `b_elem = bits/8 + 4/G` with FP16 scale + zero-point per group `G ∈ {32, 64, 128}` and the newest `R = 128` tokens kept in BF16. FP8 uses per-tensor scaling (`G = 0`, `b_elem = 1 B`).
- **Eviction / sparse selection:** *StreamingLLM* stores and reads only attention sinks + a sliding window (`evict_budget`), cutting both capacity and reads. *Quest* stores the full cache in HBM (no capacity reduction from eviction alone) and reads only the top-k pages (16 tokens/page) selected via a per-page FP16 min/max key index that must be read for all `S` tokens. Eviction scales FLOPs and bytes together, sliding along the bandwidth roof without raising `AI_attn`.

**Problem.** For model `M`, accelerator `H`, and context `S`, choose `d = (SRAM, stacks, KV bits, G, eviction)` to maximise `tokens/s(d) / tokens/s(d_0)` per added `mm²`, subject to `ΔPPL(d) ≤ 1%` and `memory(d) ≤ capacity`, tracking energy/token as a secondary model-only axis.

---

## 3. The `kvroofline` Model

Each decode step is split into a **linear group** (weights, shared by the batch) and an **attention group** (KV, per sequence), each timed on its slowest of four roofs (`tensor`, `cuda`, `hbm`, `sram`):

```
t_g = max(F_tensor/P_tensor, F_CUDA/P_CUDA, Bytes_HBM/(η_g·BW_HBM), Bytes_SRAM/BW_SRAM)
t   = T_w + B·τ_kv + t_comm + t_fixed          tokens/s = B / t
```

Key architectural effects modelled:
1. **MoE expected expert touch:** `E_t = E · (1 - (1 - k/E)^B)`, causing MoE weight traffic to expand with batch `B`.
2. **MLA under tensor parallelism:** Compressed latent KV vectors are replicated across TP ranks (`/1` rather than `/n`).
3. **CUDA-core non-GEMM ops:** Softmax and dequantisation (`c_deq = 6` FLOP/element default) execute on `P_CUDA`.
4. **Quest page index:** `(S / 16) · 2·H_kv·d_k · 2 B` per layer read every step.
5. **Capacity-capped pinned SRAM & batch limit:** Hit fraction `h ≤ min(1, C / W_set)`; feasible batch `B_max = floor((0.9·Cap - 1 GB - W_chip) / KV_seq)`, capped at `B = min(8, B_max)` in the baseline sweep.

| Parameter | Value | Source |
|---|---|---|
| SRAM density | `3.90 MB/mm²` (`263 mm²/GB`) | TSMC N5/N4 6T bitcell + periphery |
| SRAM dynamic energy | `0.10 + 0.02√C_MB` pJ/bit | CACTI 7.0 at 5 nm |
| HBM3 PHY / package | `14 / 110 mm²` per stack (`0.5×` package weight → `69 mm²`) | Synopsys HBM3 PHY; CoWoS |
| HBM3 / HBM3e energy | `3.9 / 3.5` pJ/bit | JEDEC JESD238; SK Hynix |
| H100 SXM5 | `989 T` (BF16), `67 T` (FP32), `3.35 TB/s`, `80 GB`, 5 stacks | NVIDIA Hopper whitepaper |
| Blackwell B200 (ext.) | `2,250 T` (BF16), `80 T` (FP32), `8.0 TB/s`, `192 GB`, 8 stacks | NVIDIA Blackwell whitepaper |
| Apple M5 | `15.2 T` (BF16), `3.6 T` (FP32), `153 GB/s` LPDDR5X, `24 GB` | Measured micro-benchmarks |

**Design space & quality policies.** Sweeping SRAM (`0–1024 MB`, pinned to KV or weights) × extra HBM stacks (`0–2`) × KV precision (`BF16, FP8, INT4/INT2` with `G ∈ {32,64,128}`) × eviction (`none, StreamingLLM-4k, Quest-4k, Quest-16k` where `budget < S`) across four large models (`LLaMA-3.1-8B`, `Qwen-2.5-7B`, `DeepSeek-V2-Lite`, `LLaMA-3-70B` 8×TP) evaluates **12,672 designs** (`3,168` per model: `864` in A, `1,152` in B, `1,152` in C). We evaluate both the original lenient lookup table (`data/quality_table.csv`), a **strict** policy (in-model, in-window, within one octave of `S`), and our own per-model measurements (`data/quality_table_v2.csv`).

---

## 4. Closed-Form Design Laws (L1–L3)

Verified across all `38,016` sweep rows (`4 models × 3 regimes × 3 calibrations`) in `analysis/closed_form.py`:

| Law | Formula | Key Verification |
|---|---|---|
| **L1: SRAM ceiling** | `S_SRAM ≤ t_0 / (t_0 - C/(η_min·BW)) ≤ 1 / (1 - C·η_lin / (η_min·W_chip))` | **0 of 31,680** SRAM rows exceed it; median tightness `1.000`; max gain anywhere is `1.18×` (atop StreamingLLM at 512k vs `1.34×` ceiling). Next to `15 GB` of weights, `1 GB` SRAM caps at `~1.07×`. |
| **L2: Byte-Amdahl** | `S_comp = s · β / ((1 - κ) + κ·β/r)` with `s = (n+k)/n` | **0.07%** median abs error over `3,168` rows (p95: `0.35%`); `98.1%` within `1%`; max `0.66%` across all `2,999` memory-bound attention rows. All 59 outliers `>1%` are `attn:cuda`. |
| **L3: Regime switch** | `κ > κ_c = k / ((n+k)(1 - 1/r))`, `S_sw = S*_t · κ_c / (1 - κ_c)` | INT4 g64 (`r=3.52`) vs `+2` HBM stacks (`B=8`): `κ_c=0.40`, `S_sw = 9.7k` predicted vs `9.6k` engine (`4.5k` vs `+1` stack). **0.38%** median error (max `4.42%`) across 128 cases. |

![L1 SRAM ceiling](figures/png/fig_laws_sram.png)
*Figure 5 (`fig_laws_sram.pdf`): L1 engine SRAM speedup vs closed-form ceiling across 31,680 rows (left; 0 violations) and ceiling curves set solely by per-chip weight bytes (right).*

![L2 Byte-Amdahl](figures/png/fig_laws_amdahl.png)
*Figure 6 (`fig_laws_amdahl.pdf`): L2 Byte-Amdahl parity across 3,168 rows (left) and error histogram (right); every outlier above 1% is CUDA-core-bound.*

![L3 Regime switch](figures/png/fig_laws_switch.png)
*Figure 7 (`fig_laws_switch.pdf`): L3 fixed-batch speedup of `+1`/`+2` HBM stacks vs 0-mm² compression on LLaMA-3.1-8B (`B=8` left, `B=1` right), with vertical lines marking closed-form `S_sw`.*

---

## 5. Two-Platform Empirical Validation

### 5.1 NVIDIA H100 SXM5

- **HBM bytes per step (Fig. 8):** Across 18 Nsight Compute points (`3` models, `S = 4k–128k`), analytical bytes match within **3.3% MAPE**. Because `16/18` points are slightly under-predicted by unmodelled activation/logit traffic, adding a leave-one-out `0.86 GB/step` overhead drops error to **1.2% MAPE**.
- **Decode time & split calibration (Fig. 9):** Across 29 vLLM points (`4` models, BF16/INT8/INT4, 1 and 8 GPUs), datasheet roofline (`η=1`) has `40.7%` held-out MAPE. Fitting global `η = 0.60` yields `12.9%` held-out MAPE, but shows strong context residual drift (`r = -0.94` vs `log₂ S`: `+21.6%` at `≤ 8k` to `-18.4%` at `128k`). Split efficiencies (`η_lin = 0.76`, `η_attn = 0.42`) cut held-out MAPE to **11.5%** and cure the drift (`+13.6%` to `-7.3%`).
- **Fixed-batch KV-quantisation speedup (Fig. 10):** Across 7 matched `(S, B)` pairs (`1.27–2.05×`), global calibration predicts vLLM speedups within **3.0% MAPE** (`10.8%` under split calibration).
- **LLM-Viewer cross-check:** Dense-model FLOPs, weight bytes, and KV bytes match within **0.07%**; MLA absorbed attention and MoE routed-only weights match exactly (`0.000%`).

![H100 HBM bytes validation](figures/png/fig_val_hbm.png)
*Figure 8 (`fig_val_hbm.pdf`): H100 Nsight Compute HBM byte parity (`3.3%` MAPE) and signed residual before/after `0.86 GB/step` overhead (`1.2%` LOO MAPE).*

![H100 TPOT validation](figures/png/fig_val_tpot.png)
*Figure 9 (`fig_val_tpot.pdf`): H100 TPOT parity across ideal (`40.7%`), global (`12.9%`), and split (`11.5%`) calibrations (left), and signed residual vs context (right).*

![H100 compression validation](figures/png/fig_comp_validation.png)
*Figure 10 (`fig_comp_validation.pdf`): H100 fixed-batch KV-quantisation speedup vs vLLM (`3.0%` MAPE under global calibration).*

### 5.2 Apple M5 (153 GB/s Unified LPDDR5X) & Sparse Quest Kernels

Benchmarked across 5 open models (`Qwen2.5-0.5B/1.5B/3B`, `SmolLM2-1.7B`, `TinyLlama-1.1B`), `S = 512–64k`, `B = 1–8` (`104` points), evaluated strictly **leave-one-model-out (LOMO)**:

| Tier | Calibration Source | Fitted Params | LOMO MAPE |
|---|---|---|---|
| `T0` | Datasheet roofline (`η = 1`, zero overhead) | 0 | `35.9%` |
| `T2` | Global `η` + per-layer dispatch overhead | 2 | `15.4%` |
| `T3` | Split `η_lin, η_attn` + per-layer overhead | 3 | `12.1%` |
| `T1` | Generic kernel micro-benchmarks + per-layer overhead | 1 | `11.1%` |
| `T1s` | Per-shape attention micro-benchmark + per-layer overhead | 1 | **`4.6%`** |

Key findings from M5 (Figs. 11–14):
- **Per-shape attention efficiency (Fig. 12):** Decode time is strictly linear in `S` (median `R² = 0.9996`), and its slope reveals achieved attention bandwidth ranging from `36%` (`tinyllama-1.1b`) to `80%` (`smollm2-1.7b`) of `153 GB/s`. A short micro-benchmark at the target `(H_kv, g, d_k)` shape predicts it, yielding `4.6%` LOMO MAPE (`18.1 µs/layer` dispatch) and `7.4%` median error on `S*`.
- **3-D activation layout trap (Fig. 13):** Hugging Face–style `[B, 1, H]` activations force weights to be re-read per sequence on MPS, collapsing linear bandwidth from `113.7 GB/s` (`[B, H]`) to `15.2 GB/s` at `B = 8` (`3.67×` slower vs 2D, `3.48×` vs model prediction, recovering at `B = 16`).
- **Out-of-sample Quest sparse-attention kernels (Fig. 14):** Over 40 points (`Qwen2.5-1.5B/3B`, budgets `1k` and `4k`, `S ≤ 64k`), custom Quest kernels reach **`3.41×`** speedup over dense decode. Decode time is predicted before timing within `9.6%` MAPE (`5.9%` at 1k, `13.3%` at 4k), dropping to **`6.1%` MAPE** (`3.5%` at 1k, `8.6%` at 4k) when charging the two extra memory passes of non-fused page gathers. Speedup-ratio MAPE is `17.0%`, isolating page-gather bandwidth as the main unmodelled term.

![Apple M5 TPOT parity](figures/png/fig_m5_tpot.png)
*Figure 11 (`fig_m5_tpot.pdf`): Apple M5 measured decode latency vs leave-one-model-out `T1s` predictions (`4.6%` MAPE).*

![Apple M5 decomposition](figures/png/fig_m5_decomp.png)
*Figure 12 (`fig_m5_decomp.pdf`): Apple M5 parity by tier (left) and per-shape attention bandwidth from decode slopes vs micro-benchmark (right, `33–80%` of peak).*

![Apple M5 activation layout](figures/png/fig_m5_layout.png)
*Figure 13 (`fig_m5_layout.pdf`): Apple M5 `[B,1,H]` vs `[B,H]` activation layout penalty (`3.5–3.7×` slowdown at `B=8`).*

![Apple M5 Quest validation](figures/png/fig_m5_quest.png)
*Figure 14 (`fig_m5_quest.pdf`): Apple M5 out-of-sample Quest sparse-attention speedup over dense decode (up to `3.41×`; `6.1%` gather-aware TPOT MAPE).*

---

## 6. Per-Model Measured Quality

We measured perplexity across 60 configurations (`5` model/dataset settings: `Qwen2.5-0.5B/1.5B` and `SmolLM2-1.7B` on PG-19 at 4k; `Qwen2.5-1.5B` and `TinyLlama-1.1B` on WikiText-2 at 2k) using fake-quantised attention and paired bootstrap 95% CIs (`PASS` if `CI_hi ≤ 1%`, `FAIL` if `CI_lo > 1%`, else `UNRESOLVED`; total `19 PASS / 12 UNRESOLVED / 29 FAIL`):

| KV Setting | Measured ΔPPL Range | Gate (PASS / UNRES / FAIL) | Verdict |
|---|---|---|---|
| `INT8`, `G = 64` or `128` | `-0.01%` to `+0.11%` | **5 / 0 / 0** (+`1/0/0` at `G=32`) | Safe everywhere |
| `INT4`, `G = 64` | `+0.70%` to `+1.77%` | 1 / 2 / 2 | Borderline; check per model |
| `INT4`, `G = 128` | `+1.13%` to `+2.53%` | 0 / 2 / 3 | Mostly fails gate |
| `INT2` (`G = 32/64/128`) | `+42.6%` to `+811.0%` | 0 / 0 / 3 | Catastrophic failure |
| `FP8` (per-tensor scale) | `+0.27%` (TinyLlama) to `+97.8%` (Qwen-1.5B) | 1 / 1 / 3 | Fails on Qwen key outliers |
| `StreamingLLM-1k` | `+1.49%` to `+3.53%` | 0 / 1 / 4 | Fails gate |
| `Quest-1k` | `+0.01%` to `+17.0%` (wide CI on PG-19) | 3 / 2 / 0 | Preserves quality far better |
| `INT8 g64 + Quest-1k` | `+0.12%` to `+16.9%` | 2 / 2 / 0 (4 settings) | Safe on 2/4, wide CI on 2/4 |
| `INT4 g64 + Quest-1k` | `+0.74%` to `+8.45%` | 1 / 1 / 3 | Compounds error on Qwen |

![Measured quality v2](figures/png/fig_quality_v2.png)
*Figure 15 (`fig_quality_v2.pdf`): Measured `ΔPPL` with 95% bootstrap CIs across five settings (open markers: WikiText-2; dashed line: 1% gate).*

---

## 7. Design-Space Exploration Results and Mechanisms

### 7.1 Headline Results (LLaMA-3.1-8B on H100)

| Context | Option | B | Speedup | +mm² | Energy (mJ/tok) | Quality Note |
|---|---|---:|---:|---:|---:|---|
| **8k** | Baseline (BF16) | 8 | `1.00×` | 0 | 245.7 | — |
| | +1 GB SRAM (pin weights) | 8 | `1.05×` | 263 | 271.8 | none needed |
| | +2 HBM stacks | 8 | `1.40×` | 138 | 203.7 | none needed |
| | INT8 KV / INT4 g64 KV | 8 | `1.22×` / `1.35×` | 0 | 207.6 / 188.8 | INT8 safe / INT4 borderline |
| | INT8 / INT4 g64 + 2 stacks | 8 | **`1.71×` / `1.89×`** | 138 | 173.1 / 157.7 | INT8 safe / INT4 borderline |
| **128k** | Baseline (BF16) | 3 | `1.00×` | 0 | 1,828.4 | — |
| | +1 GB SRAM | 3 | `1.02×` | 263 | 2,079.1 | none needed |
| | +2 HBM stacks | 4 | `1.48×` | 138 | 1,428.9 | none needed |
| | INT8 KV + Quest-16k | 6 | **`4.77×`** | 0 | 395.2 | INT8 safe\* |
| | INT4 g64 KV + Quest-16k | 8 | **`6.23×`** | 0 | 306.8 | INT4 borderline\* |
| | INT8 / INT4 g64 + Quest-16k + 2 stacks | 8 | `7.71×` / `8.72×` | 138 | 287.2 / 256.0 | INT8 safe\* / INT4 borderline\* |
| **512k (2 GPUs)** | Baseline (BF16) | 1 | `1.00×` | 0 | 6,954.8 | — |
| | +1 GB SRAM | 1 | `1.02×` | 263 | 7,850.6 | none needed |
| | +2 HBM stacks | 2 | `1.54×` | 138 | 5,230.6 | none needed |
| | INT8 KV + Quest-16k | 3 | `7.87×` | 0 | 879.6 | INT8 safe\* |
| | INT4 g64 KV + Quest-16k | 6 | `11.15×` | 0 | 629.2 | INT4 borderline\* |
| | INT8 / INT4 g64 + Quest-16k + 2 stacks | 5 / 8 | **`13.62×` / `16.96×`** | 138 | 590.2 / 479.4 | INT8 safe\* / INT4 borderline\* |

\* *Quest-16k quality at 128k/512k is from the lookup table and not directly measured at those contexts.*

![Best per knob family](figures/png/fig_family_speedup.png)
*Figure 16 (`fig_family_speedup.pdf`): Best quality-gated (`ΔPPL ≤ 1%`) speedup per knob family across 8k, 128k, and 512k for LLaMA-3.1-8B on H100.*

### 7.2 Worked Example: Deconstructing the 6.23× Gain at 128k

- **BF16 (`B = 3`, 91 tok/s):** `15.0 GB` weights + `51.5 GB` KV for 3 tokens = **`22.2 GB/token`** (`5.0 GB` weights + `17.2 GB` KV).
- **INT8 + Quest-16k (`B = 6`, 435 tok/s, `4.77×`):** **`4.65 GB/token`** (`2.50 GB` weights + `1.08 GB` KV + `1.07 GB` page index).
- **INT4 g64 + Quest-16k (`B = 8`, 568 tok/s, `6.23×`):** `15.0 GB` weights + `4.9 GB` KV + `8.6 GB` Quest page index for 8 tokens = **`3.56 GB/token`** (`1.87 GB` weights + `0.62 GB` KV + `1.07 GB` index). Crucially, **the page index now exceeds the quantised KV payload itself**, bounding sparse eviction gains. In L2 terms, `κ=0.77`, `r=10.2`, `β=8/3` predict `6.2×` directly.

![Worked example at 128k](figures/png/fig_worked_example.png)
*Figure 17 (`fig_worked_example.pdf`): HBM traffic per generated token (left) and speedup over BF16 (right) for LLaMA-3.1-8B at 128k on one H100.*

### 7.3 Iso-Area Frontier and Cross-Model Generalisation

![Iso-area frontier](figures/png/fig_iso_area.png)
*Figure 18 (`fig_iso_area.pdf`): Best gated speedup under an added-area budget—co-design leads everywhere, with the steepest return at `69–138 mm²` (`1–2` HBM stacks) and negligible return from SRAM beyond `138 mm²`.*

![Cross-model comparison](figures/png/fig_cross_model.png)
*Figure 19 (`fig_cross_model.pdf`): Best single-lever quality-gated speedup across four architectures on H100 (`70B` on 8 GPUs). At 128k, zero-area compression yields `6.23×` on LLaMA-3.1-8B, `3.81×` on Qwen-2.5-7B (`B` rises `7→8`), `2.67×` on DeepSeek-V2-Lite (MLA fits `B=8` in BF16 and MoE weights expand with `B`), and `2.68×` on LLaMA-3-70B (8 GPUs fit `B=8`); at 512k all four jump to `7.89–11.15×`.*

### 7.4 Five Architectural Mechanisms

![Speedup decomposition](figures/fig_decomposition.png)
*Figure 20 (`fig_decomposition.png`): Speedup decomposition into fixed-batch traffic reduction (blue) and capacity-unlocked batch expansion (orange) across 128k and 512k on H100.*

1. **Traffic cut vs batch expansion & H100 vs B200 (Fig. 20):** On H100 at 128k, `6.22× = 3.31×` (fixed batch) `× 1.88×` (batch expansion `3→8`), meaning batch expansion accounts for `35%` of log-gain at 128k and `30–50%` at 512k. On a 192 GB Blackwell B200 (`8 TB/s` HBM3e), LLaMA-3.1-8B fits `B = 8` in BF16 at 128k, so batch expansion vanishes (`1.00×`) and speedup drops to `5.34×` (`9.91× = 7.41 × 1.34` at 512k).

![Bottleneck oscillation](figures/fig_phase_oscillation.png)
*Figure 21 (`fig_phase_oscillation.png`): Dominant bottleneck map across `(S, B)` for LLaMA-3.1-8B on one H100—quantising KV shifts `attn:hbm` to `linear:hbm`; quantising weights shifts it back.*

2. **Bottleneck oscillation (Fig. 21):** Across feasible `(S, B)` cells, BF16 is `23.6%` `attn:hbm` / `76.4%` `linear:hbm`; INT4 KV drops `attn:hbm` to `14.1%` (`linear:hbm` `85.9%`); adding W8 weight quantisation swings `attn:hbm` back to `28.4%`. Tensor-core saturation (`linear:tensor`) occurs only at `B ≥ 128–256`.
3. **Conditional CUDA-core ceiling:** Attention binds on FP32 CUDA cores only when dequantisation exceeds `c*_deq ≈ AI_ridge,CUDA · b_elem` (`11.2` FLOP/elem for INT4 g64 on H100, `21.3` for INT8, `6.25` for INT2). Standard kernels (`c_deq = 6`) stay HBM-bound on H100 (`CUDA/HBM` ratio `0.72`); transform coding (`c_deq ≥ 12`, e.g., AATC with ratio `1.75`), CUDA-core attention, or lower-CUDA-ridge GPUs (B200, ridge `≤ 10`) trip the CUDA ceiling.
4. **SRAM after eviction:** Even when eviction shrinks the working set to `512–4096` tokens so `0.5–1 GB` SRAM reaches `h_kv = 1.0`, weight reads cap throughput gains at `+1–4%`.

![3D Co-design hypervolume](figures/fig_hypervolume.png)
*Figure 22 (`fig_hypervolume.png`): 3D `(speedup, added area, energy/token)` Pareto hypervolume—co-design expands dominated hypervolume by `33–184%` over hardware-only and compression-only fronts combined.*

5. **Co-design hypervolume & energy axis (Fig. 22):** Combined hardware–compression designs expand the 3D `(speedup, area, energy)` hypervolume by **33–184%** across three models and three regimes (`+184%` at 8k, `+40%` at 128k, `+47%` at 512k on LLaMA-3.1-8B). Modelled energy per token drops by `83.2%` at 128k and `91.0%` at 512k under compression (`86.0–93.1%` with `+2` HBM stacks), whereas `+1 GB` SRAM *increases* energy per token by `10.6–13.7%`.

---

## 8. Sensitivity, Evidence Robustness, and Limitations

Across 18 perturbations (`scripts/sensitivity.py`), **no cost or behavioural constant** (SRAM density `±30%`, SRAM/HBM energy, package weight `0.25–0.75`, access skew `θ=0.5`, prefix sharing `ρ=0.2`, dequantisation `3–10` FLOP/elem) changes the zero-area winner, and SRAM on BF16 never exceeds `1.08×`. Only workload and evidence **drivers** change magnitudes:

| Driver Perturbation | 8k (A) | 128k (B) | 512k (C) |
|---|---:|---:|---:|
| Default (`1%` gate, `B ≤ 8`, global `η`) | `1.36×` | `6.23×` | `11.15×` |
| Tighter quality gate (`0.5%`) | `1.36×` | `2.70×` | `2.14×` |
| Quality deltas `×1.5` | `1.36×` | `6.23×` | `2.14×` |
| Strict quality evidence policy | `1.36×` | `6.23×` | `1.00×` |
| Batch cap `B ≤ 4` / `B ≤ 16` | `1.19×` / `1.63×` | `4.08×` / `7.27×` | `9.47×` / `11.15×` |
| Split calibration (`η_lin=0.76, η_attn=0.42`) | `1.58×` | `7.31×` | `12.08×` |

![Sensitivity tornado](figures/png/fig_sensitivity.png)
*Figure 23 (`fig_sensitivity.pdf`): Zero-area speedup sensitivity across 18 perturbations (grey: cost/behaviour constants; blue: policy/workload drivers).*

![Strict vs lenient quality](figures/png/fig_strict.png)
*Figure 24 (`fig_strict.pdf`): Lenient vs strict quality evidence across all four swept models.*

![Batch cap sensitivity](figures/png/fig_batch_cap.png)
*Figure 25 (`fig_batch_cap.pdf`): 128k speedup and TPOT vs batch cap `B`; uncapped INT4+Quest fits `B = 11` and reaches `7.26×`.*

**Limitations.** (1) Analytical model, not cycle-accurate; DSE does not yet charge random page-gather bandwidth (`17%` Quest speedup-ratio error on M5). (2) Quality measured on `≤ 3B` models at `2–4k` tokens; `128k/512k` quality and Quest-16k are extrapolated. (3) Automated audit ([`DATA_AUDIT.md`](../data/DATA_AUDIT.md)) flagged that H100 CSV energy is derived rather than physical (all energy numbers are model-only), some H100 rows lack raw generator logs, and `quality_table.csv` lacks model attribution beyond LLaMA-3.1-8B. (4) SRAM bandwidth is held fixed up to 1 GB (favouring SRAM, yet it still loses). (5) Colab T4 run used emulated BF16 (`46 GB/s`) and was discarded; notebook now selects FP16 on pre-Ampere GPUs. (6) Decode only; prefill is out of scope.

---

## 9. Detailed Verdict and Architectural Recommendations

![Verdict matrix](figures/png/fig_verdict.png)
*Figure 26 (`fig_verdict.pdf`): Verdict matrix for LLaMA-3.1-8B on H100 (`512k` on 2 GPUs). Orange frames mark highest raw speedup per context; zero-area compression dominates from 128k onward while SRAM stalls at `≤ 1.05×` everywhere.*

### 9.1 Verdict by Context Length

| Context Regime | Dominant Bottleneck | 0 mm² Winner | +Area Winner | Model Energy | Governing Law | Verdict |
|---|---|---|---|---|---|---|
| **Short (`≤ 8k`)** | Weights (`64–90%` of traffic) | INT8 KV (`1.22×`) or INT4 g64 (`1.35×`) | `+2` HBM stacks + INT8/INT4 (`1.71–1.89×`, `138 mm²`) | `-15%` to `-36%` | L3 (`κ < κ_c`) | **Buy HBM bandwidth.** Weights dominate; mild KV quantisation stacks cleanly; SRAM (`1.05×`) wastes die area. |
| **Switch (`10–32k`)** | Crossover (`κ ≈ κ_c`) | INT4 g64 (`>1.4×`) / INT8 (`>1.25×`) | Co-design `+1–2` stacks + quant | `-30%` to `-55%` | L3 (`S_sw ≈ 9.7k`) | **Inflection point.** Compression overtakes `+2` HBM stacks at `9.7k` (`B=8`); prioritise compression past `S*`. |
| **Long (`128k`)** | KV traffic (`65–79%`) + capacity (`B=3`) | INT8+Quest-16k (`4.77×`) or INT4+Quest (`6.23×`) | `+2` HBM stacks atop compression (`7.71–8.72×`) | `-78%` to `-86%` | L2 (`β=8/3, r=10.2`) | **Compress first at `0 mm²`.** Unlocks batching and slashes KV traffic; HBM then relieves exposed weights. |
| **Ultra-Long (`512k+`)** | Capacity crisis (`68.7 GB/seq`, `B=1`) | INT8+Quest-16k (`7.87×`) or INT4+Quest (`11.15×`) | Compress + 2 HBM stacks (`13.62–16.96×`) | `-87%` to `-93%` | L2 (`β` up to `8×`) | **Mandatory co-design.** Hardware alone caps at `1.54×`; compression + HBM unlocks `14–17×`. |

### 9.2 Verdict by Lever Family and Compression Technique

| Lever / Method | Verdict | Silicon Cost | Quality Risk | Architectural Rationale |
|---|---|---|---|---|
| **On-chip SRAM (`64–1024 MB`)** | **Do not add** | `263 mm²/GB` | None | Capped by L1 at `≤ 1.05×` on BF16 (`17–66×` worse speedup/mm² than HBM) and `+1–4%` even after eviction; increases modelled energy (`+11–14%`). |
| **Extra HBM stacks (`+1` to `+2`)** | **Buy at 8k; pair at 512k** | `69 mm²/stack` | None | Highest hardware speedup/mm² at 8k; expands bandwidth + batch capacity together, and regains value at 128k/512k once KV shrinks. |
| **INT8 KV (`G = 64/128`)** | **Safe default** | `0 mm²` | Passes 5/5 (`≤ 0.11%`) | Halves KV footprint and traffic with zero measurable quality loss; unlocks `2×` batch at 128k (`4.77×` with Quest) and `3×` at 512k (`7.87×`). |
| **INT4 g64 KV** | **Conditional / verify** | `0 mm²` | Borderline (`+0.7–1.8%`) | Best 0-mm² density (`6.23×` at 128k, `11.15×` at 512k), stays HBM-bound on H100 (`c_deq=6 < 11.2`), requires per-model quality sign-off. |
| **FP8 (per-tensor)** | **Avoid on outlier models** | `0 mm²` | Fails Qwen (`+88–98%`) | Safe on TinyLlama (`+0.27%`) but breaks models with key outlier channels; needs per-channel or group scaling. |
| **INT2 KV** | **Reject** | `0 mm²` | Fails (`+43–811%`) | Catastrophic perplexity collapse and risks hitting the H100 CUDA-core dequant ceiling (`c*_deq = 6.25`). |
| **StreamingLLM** | **Reject at 1k–4k** | `0 mm²` | Fails 4/5 at 1k | Discards long-range middle tokens (`+1.5–3.5%` ΔPPL); viable only if sliding-window amnesia is acceptable. |
| **Quest (top-k pages)** | **Strong for `S ≥ 64k`** | `0 mm²` | Low at 1k (3/5 pass) | Cuts KV reads up to `3.4×` measured on M5; watch page-index traffic (`8.6 GB` at 128k) and non-fused gather overhead. |
| **Hardware + Comp Co-design** | **Pareto optimal** | `69–138 mm²` | Matches comp | Expands 3D `(speedup, area, energy)` hypervolume by `33–184%` by curing the weight ↔ KV bottleneck oscillation. |

### 9.3 Verdict by Model Architecture and Deployment Profile

| Model / Scenario | Primary Bottleneck | Verdict & Expected Impact |
|---|---|---|
| **Dense GQA 7–8B (`LLaMA-3.1-8B`, `Qwen-2.5-7B`)** | Capacity at `≥ 128k` (8B); weights at 8k | Largest compression winners: LLaMA-3.1-8B gets `4.8–6.2×` at 128k (`0 mm²`) and `13.6–17.0×` at 512k (`+2` stacks); Qwen-2.5-7B (`g=7`, `S*=31k`) gets `3.8×` at 128k and `9.8–15.8×` at 512k. |
| **Large Multi-GPU 70B (`LLaMA-3-70B`, 8×TP)** | Weight reads (`139 GB`) until `S*=53k` | 8 GPUs avoid capacity starvation at 128k (`B=8` fits), capping compression at `2.68×`; at 512k compression jumps to `7.89×` (`10.80×` with `+2` stacks). |
| **MoE + MLA (`DeepSeek-V2-Lite / V2`)** | MoE weights + high `AI_attn` (`S*=72k`) | MLA shrinks KV `4–10×` natively, pushing `S*` to 72k and approaching the tensor ridge on V2 (`242–860 FLOP/B`). `2.67×` at 128k, `8.40–11.76×` at 512k. |
| **High-Capacity HBM3e GPU (B200 vs H100)** | Traffic-only at 128k (`192 GB` fits `B=8`) | Eliminates 128k capacity wall (`β=1.00`), leaving pure traffic savings (`5.34×` vs H100's `6.22×`); watch B200's lower CUDA ridge (`≤ 10 FLOP/B`). |
| **Unified-Memory Edge (Apple M5, 153 GB/s)** | Per-shape `η_attn` & 3-D layout | Expect `36–80%` attention efficiency by head shape; avoid `[B,1,H]` layouts (`3.7×` slowdown) and fuse Quest gathers (`>3.4×` speedup). |
| **Strict Quality Production** | Missing `>4k` quality data | Deploy **INT8 KV (`G=64/128`)** immediately; add HBM stacks where area permits; hold INT4 g64 & Quest-16k pending `≥ 32k` per-model checks. |

---

## 10. Conclusion

`kvroofline` turns the SRAM-vs-HBM-vs-compression trade-off into an area-normalised, quality-gated ranking verified against H100 counters, vLLM, and Apple M5 measurements. Three closed-form laws explain every ranking: SRAM is strictly bounded by the weight bytes it replaces (L1), compression follows a byte-level Amdahl law amplified by unlocked batch capacity (L2), and zero-area compression overtakes HBM expansion past `~10k` tokens at `B=8` (L3). Architects should add HBM stacks at short contexts, deploy INT8 (or verified INT4) + sparse attention at long contexts, co-design both at ultra-long contexts, and never spend die area on extra SRAM for decode.

---

## Reproduction

```bash
pip install -r requirements.txt && python -m pytest -q tests
python scripts/audit_data.py
python scripts/validate.py --hbm data/hbm_bytes.csv --fit-hbm-overhead
python scripts/validate.py --meas data/measurements.csv --fit --fit-split --holdout 4
python scripts/run_dse.py --model llama3.1-8b --hw h100 --quality-csv data/quality_table.csv --calib data/calib.json
python scripts/sensitivity.py
python analysis/report_analysis.py && python analysis/closed_form.py && python analysis/headline_table.py
python analysis/diagrams.py && python analysis/m5_validation.py && python analysis/quality_v2.py
python analysis/cuda_ceiling_study.py && python analysis/frontier_schemes.py
python analysis/sram_budget_sweep.py && python analysis/hypervolume_and_validation.py
```
