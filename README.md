# KV-Roofline

**Roofline-Guided Design-Space Exploration for KV-Cache-Bound Long-Context LLM Inference**
Harsh Kapoor, Ashlin K. Sunil · IIIT Hyderabad · Advanced Memory Circuits and Systems

[![Tests](https://img.shields.io/badge/tests-42%20passed-brightgreen.svg)](tests/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](requirements.txt)

Generating each token of a long-context LLM reads every weight and the whole KV cache from memory, so decode
is limited by memory traffic, not compute. This project asks which option buys the most decode throughput per
mm² of added silicon while perplexity rises by at most 1%: **more on-chip SRAM, more HBM stacks, or KV-cache
compression**. It contains an analytical model (`kvroofline`), a 12,672-design sweep, three closed-form laws,
validation on an H100 and an Apple M5, and per-model quality measurements.

![The question: SRAM, HBM or KV compression?](docs/figures/png/fig_overview.png)

| Deliverable | Where |
|---|---|
| Report (paper) | [`docs/FINAL_PAPER.pdf`](docs/FINAL_PAPER.pdf), source [`docs/FINAL_PAPER.tex`](docs/FINAL_PAPER.tex) |
| Report (markdown) | [`docs/FINAL_REPORT.md`](docs/FINAL_REPORT.md) |
| Slides (26, PDF) | [`docs/KV_Roofline_Slides.pdf`](docs/KV_Roofline_Slides.pdf) |
| Project page (follow-along for the talk, with an interactive explorer) | [`docs/index.html`](docs/index.html), published with GitHub Pages |
| Headline numbers | [`results/report/headline_configs.csv`](results/report/headline_configs.csv) |
| Run on any Colab GPU | [`notebooks/colab_gpu_runs.ipynb`](notebooks/colab_gpu_runs.ipynb) |

---

## Results

### Verdict: what to build at each context length

LLaMA-3.1-8B on one H100 (512k on two GPUs), every design within 1% perplexity, speedup over the BF16 baseline.

| Context | What limits decode | Build | Result | Skip |
|---|---|---|---|---|
| **8k** | Weights, 64% of bytes; batch 8 fits easily (687 tok/s) | INT8 KV (free), then **+2 HBM stacks** | INT8 alone 1.22× (0 mm²); INT8 + 2 stacks **1.71×**; INT4 g64 1.89× (138 mm²) | SRAM (1.05× for 263 mm²); eviction (cache is only a third of the traffic) |
| **128k** | KV cache, 77% of bytes, and only 3 sequences fit (91 tok/s) | **INT8 KV + Quest-16k**, then +2 stacks | **4.77×** (INT8) to **6.23×** (INT4) at 0 mm²; 7.7–8.7× with +2 stacks; energy per token −78 to −83% | SRAM (1.02×); HBM alone (1.48×) |
| **512k** | Capacity: one sequence needs 68.7 GB, two GPUs fit B = 1 (48 tok/s) | Compress **first**, then **+2 stacks** | 7.9–11.2× at 0 mm²; **13.6–17.0×** with +2 stacks; energy −93% | HBM alone (1.54×); SRAM (1.02×) |

![Speedup of every option at every context length](docs/figures/png/fig_verdict.png)

**Why it changes.** At 8k the step is dominated by weights, so bandwidth helps every byte and compression can only
shave a third of the traffic. At 128k the KV cache is most of the traffic *and* limits the batch, so compression
(fewer bytes per token, more sequences per step) fixes both walls at no area cost; once it does, the weights
are the wall again and extra HBM pays. At 512k capacity decides everything: only compression raises the batch.
Between the sampled lengths the closed-form law L3 gives the switch: compression overtakes +2 stacks at 9.7k tokens
(INT4 g64), 19k (FP8) or 7.5k (INT2) for LLaMA-3.1-8B at batch 8.

| Lever | Verdict | Evidence |
|---|---|---|
| On-chip SRAM | **Never worth it for decode**: ≤ 1.05× per GB, 17–66× less speedup per mm² than one HBM stack | L1: 0 of 31,680 rows beat the ceiling; ≤ 1.08× under any perturbation |
| More HBM stacks | **Buy at short context, and on top of compression at long context** | ranking unchanged by every constant |
| INT8 KV | **Safe default**, free at any length | passes the 1% gate on 5 of 5 models (≤ 0.11%) |
| INT4 g64 KV | **Borderline**: check per model | +0.7 to +1.8% measured (1 pass, 2 unresolved, 2 fail) |
| Quest (top-k pages) | **Largest long-context lever**, least validated | decode time within 6.1% (M5 kernels); Quest-16k quality at 128k/512k **not measured** |
| StreamingLLM, FP8 per-tensor, INT2 | **Avoid** | fail the gate (StreamingLLM 4 of 5 models; FP8 on Qwen; INT2 +43 to +811%) |

![Where the 6.2× comes from](docs/figures/png/fig_worked_example.png)

**How much to trust it.** *High:* SRAM ≪ HBM at every length, and compression beating HBM above the L3 switch point.
*Medium:* the size of the long-context compression gain: it falls to 2.70× at 128k and 2.14× at 512k under a 0.5% gate, to
1.00× at 512k with strict quality evidence, and spans 4.1–7.3× at 128k over batch caps of 4–16.
*Low (extrapolated):* Quest-16k quality at 128k/512k, H100 energy (model-only), the two-GPU 512k case.

**Closed-form laws** (verified on every sweep row, `analysis/closed_form.py`)

| Law | Statement | Check |
|---|---|---|
| L1 SRAM ceiling | S ≤ 1 / (1 − C/W): SRAM only removes the bytes it holds | 0 of 31,680 rows exceed it |
| L2 Byte-Amdahl | S = β / ((1−κ) + κβ/r): compression speeds up only the KV share κ | 0.07% median error |
| L3 Regime switch | compression beats +k of n stacks once κ > k / ((n+k)(1−1/r)) | 0.4% median error (switch at 9.7k vs 9.6k tokens) |

**Validation**

| Platform | Check | Error |
|---|---|---|
| H100 | HBM bytes per step vs Nsight Compute (18 points) | 3.3% MAPE (1.2% with overhead term) |
| H100 | decode time, held-out (29 points) | 12.9% (11.5% split calibration) |
| H100 | KV-quantisation speedup vs vLLM (7 pairs) | **3.0%** |
| H100 | FLOPs and bytes vs LLM-Viewer equations (dense models) | < 0.07% |
| Apple M5 | decode time, models left out of the fit (5 models, 104 points) | **4.6%** |
| Apple M5 | Quest sparse-attention decode time (40 points, predicted before timing) | **6.1%** (speedup ratio 17%) |

**Measured quality** (5 small models, PG-19 4k / WikiText-2 2k, paired 95% CIs): INT8 KV passes the 1% gate
on 5/5; INT4 g64 is +0.7 to +1.8% (1 pass, 2 unresolved, 2 fail); StreamingLLM-1k fails; per-tensor FP8 fails
on Qwen because of outlier channels.

**Limits.** Analytical, not cycle-accurate; quality measured on ≤ 3B models at ≤ 4k tokens; page-gather cost
not yet charged in the sweep; H100 inputs audited but not re-measured (energy figures are model-only, see
[`data/DATA_AUDIT.md`](data/DATA_AUDIT.md)); area and energy constants from the literature; decode only. A
Colab T4 run used emulated BF16 and was discarded; the notebook now selects FP16 on pre-Ampere GPUs.

---

## Project page

`docs/index.html` is a one-page follow-along for the talk: one section per slide (numbered like the deck), the
verdict at the top, live versions of the three laws, and an explorer over the 12,672-design sweep (pick a model,
context, quality gate and area budget; get the best design and the best option per lever). A "More results"
section (collapsible, for reading afterwards) adds all four models, the iso-area frontier, the speedup
decomposition, energy, mechanisms, validation and quality tables, robustness, assumptions, a glossary and
download links. It is built phone-first: related figures are grouped into swipeable carousels (swipe or use the
arrows), images are small WebP files (about 0.9 MB for all figures; full resolution loads only when you tap to
zoom), the sweep data loads only when the explorer is reached, and a QR code at the top opens the page on a phone.
It is plain HTML/CSS/JS with no build step and no external requests. To publish: *Settings → Pages → Deploy from a branch →
`master` / `/docs`*; the site is then at `https://<user>.github.io/KV-Roofline/`. To view locally, run
`python3 -m http.server` inside `docs/` and open `localhost:8000` (the explorer loads a JSON file, so it needs a server).

---

## Quick start

```bash
pip install -r requirements.txt                 # numpy, pandas, scipy, matplotlib, pytest, tabulate
python -m pytest -q tests                       # 42 tests

python scripts/run_dse.py --model llama3.1-8b --hw h100 \
       --quality-csv data/quality_table.csv --calib data/calib.json      # one sweep -> results/sweeps/
python analysis/closed_form.py                  # laws L1-L3
python analysis/headline_table.py               # headline options
```

### Reproduce everything

```bash
# model, sweeps and analyses (CPU only, minutes)
python scripts/audit_data.py                                        # data/DATA_AUDIT.md
python scripts/validate.py --hbm data/hbm_bytes.csv --fit-hbm-overhead
python scripts/validate.py --meas data/measurements.csv --fit --fit-split --holdout 4 --calib-out data/calib_split.json
for m in llama3.1-8b qwen2.5-7b deepseek-v2-lite llama3-70b; do
  python scripts/run_dse.py --model $m --hw h100 --quality-csv data/quality_table.csv --calib data/calib.json
  python scripts/run_dse.py --model $m --hw h100 --quality-csv data/quality_table.csv --calib data/calib.json \
         --strict-quality --out results/sweeps/strict/${m}_h100; done
python scripts/run_dse.py --model llama3.1-8b --hw h100 --quality-csv data/quality_table.csv \
       --calib data/calib_split.json --out results/sweeps/robustness/llama3.1-8b_h100_splitcalib
python scripts/sensitivity.py
python analysis/report_analysis.py && python analysis/closed_form.py && python analysis/headline_table.py
python analysis/cuda_ceiling_study.py && python analysis/frontier_schemes.py
python analysis/sram_budget_sweep.py && python analysis/hypervolume_and_validation.py
python analysis/diagrams.py             # overview, pipeline, worked example, verdict figures
python analysis/export_png.py           # PNG copies of every figure in docs/figures/png/ (pip install pymupdf)
python analysis/export_site_data.py     # data for the project-page explorer
python analysis/export_site_images.py   # lightweight WebP images for the project page (pip install pillow)

# measurements (Apple silicon or CUDA)
pip install -r requirements-gpu.txt
python scripts/measure_decode_local.py --bench                      # kernel micro-benchmarks
python scripts/measure_decode_local.py --model-id Qwen/Qwen2.5-1.5B --key qwen2.5-1.5b --check \
       --S 512 2048 8192 16384 32768 65536 --B 1 2 4 8
python scripts/measure_decode_local.py --model-id Qwen/Qwen2.5-1.5B --key qwen2.5-1.5b \
       --S 8192 16384 32768 65536 --B 1 4 8 --quest 1024 4096 --out data/measurements_m5_quest.csv
python scripts/measure_quality.py --model-id Qwen/Qwen2.5-1.5B --key qwen2.5-1.5b --dataset pg19 \
       --contexts 4096 --bits 8 4 --groups 64 128 --fp8 --streaming 1024 --quest 1024
python analysis/m5_validation.py && python analysis/quality_v2.py

# report
cd docs && pdflatex FINAL_PAPER && bibtex FINAL_PAPER && pdflatex FINAL_PAPER && pdflatex FINAL_PAPER
```

### Other GPUs (Google Colab)

Build the code bundle with
`zip -r kvroofline_colab.zip README.md kvroofline scripts analysis tests data/calib.json data/calib_split.json data/quality_table.csv requirements.txt requirements-gpu.txt -x '*__pycache__*'`,
open `notebooks/colab_gpu_runs.ipynb` on a GPU runtime, upload the zip and run all cells. Then
`python scripts/import_colab.py results_<gpu>.zip` adds the measurements and prints the validation errors
for that GPU (outputs in `results/m5/<gpu>_*`).

---

## Repository layout

```
KV-Roofline/
├── kvroofline/            the analytical model (pure Python, no GPU needed)
│   ├── engine.py          step time, max batch, crossover, calibration
│   ├── laws.py            closed-form laws L1-L3
│   ├── models.py          11 model configs (4 large swept, 5 small measured, 2 reference)
│   ├── hardware.py        H100, H200, A100, B200, L4, RTX 4090, T4, Apple M5
│   ├── compression.py     KV quantisation, StreamingLLM, Quest
│   ├── sram.py · cost.py · quality.py · dse.py · layerwise.py · plots.py
├── scripts/               command-line tools
│   ├── run_dse.py         design-space sweep  -> results/sweeps/<model>_<hw>/
│   ├── validate.py        H100 byte and decode-time validation, calibration fits
│   ├── sensitivity.py     constant and driver perturbations -> results/report/sensitivity.csv
│   ├── audit_data.py      data provenance checks -> data/DATA_AUDIT.md
│   ├── measure_decode_local.py · measure_quality.py      Apple-silicon / CUDA measurements
│   ├── measure_decode.py · measure_vllm.py · ncu_hbm_bytes.sh · parse_ncu.py   H100 tools
│   └── import_colab.py    ingest a Colab results zip
├── analysis/              scripts behind the report; each writes to results/<name>/ and docs/figures/
│   ├── report_analysis.py         H100 validation, DSE, robustness       -> results/report/
│   ├── headline_table.py          headline options                       -> results/report/
│   ├── closed_form.py             laws L1-L3 checked on every row        -> results/laws/
│   ├── m5_validation.py           Apple M5 tiers, layout, Quest kernels  -> results/m5/
│   ├── quality_v2.py              measured quality and gate              -> results/quality/
│   ├── cuda_ceiling_study.py      CUDA-core ceiling                      -> results/cuda_ceiling/
│   ├── frontier_schemes.py        speedup decomposition                  -> results/frontier/
│   ├── sram_budget_sweep.py       SRAM after eviction                    -> results/frontier/
│   ├── diagrams.py                overview, pipeline, worked-example and verdict figures
│   ├── export_png.py              PDF figures -> docs/figures/png/ (for README, web, slides)
│   ├── export_site_data.py        sweeps -> docs/data/sweep.json (project-page explorer)
│   ├── export_site_images.py      figures -> docs/img/*.webp (project-page images; needs pillow)
│   └── hypervolume_and_validation.py  co-design hypervolume, LLM-Viewer  -> results/hypervolume/
├── data/                  inputs and measurements
│   ├── measurements.csv · hbm_bytes.csv · calib.json · calib_split.json    H100
│   ├── measurements_m5.csv · measurements_m5_quest.csv · measurements_m5_layout3d.csv   Apple M5
│   ├── quality_table.csv (original) · quality_table_v2.csv (measured, 5 models)
│   ├── DATA_AUDIT.md
│   └── raw/               run logs and micro-benchmarks
├── results/               every generated number (CSV / JSON / plots)
│   ├── sweeps/            <model>_h100/ (sweep, Pareto, plots, RECOMMENDATIONS.md), strict/, robustness/
│   └── report/ · laws/ · m5/ · quality/ · cuda_ceiling/ · frontier/ · hypervolume/
├── docs/
│   ├── FINAL_PAPER.tex / .pdf · references.bib   the report (20 pages)
│   ├── figures/           report figures (PDF) and figures/png/ (same, for the web)
│   ├── FINAL_REPORT.md    markdown version of the report
│   ├── KV_Roofline_Slides.pdf   the talk (26 slides)
│   ├── index.html · assets/ · data/sweep.json   the project page (GitHub Pages, served from docs/)
│   └── course/            mid-evaluation deck and literature review
├── notebooks/colab_gpu_runs.ipynb   measurement campaign on any Colab GPU
├── tests/                 42 unit tests
└── models/                local model weights for measurements (git-ignored)
```

---

## How the model works

Each decode step is split into a linear group (weights, read once and shared by the batch) and an attention
group (each sequence reads its own KV cache), each timed on its slowest roof (HBM, SRAM, tensor cores, CUDA cores):

```
t = T_w + B·τ_kv + t_comm + t_fixed          tokens/s = B / t
```

`T_w`: time to read the weights · `B·τ_kv`: time to read the KV cache, per sequence × batch ·
`t_comm`: communication between GPUs · `t_fixed`: launch overhead. The engine also models quantisation
metadata, dequantisation and softmax on CUDA cores, the Quest page index, SRAM hit rate, MoE expert touch,
MLA under tensor parallelism and memory-capacity limits; area and energy come from published die data.
See Sections IV–V of the report.
