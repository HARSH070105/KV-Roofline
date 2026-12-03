# DSE results: qwen2.5-7b on h100

Quality source: **measured table data/quality_table.csv**; gate = 1.0%; theta = 1.0; rho = 0.0; batch mode = max; dequant FLOPs/elem = 6.0; attention unit = tensor; quality policy = STRICT (model-attributed, <= native context, unmeasured fails); batch cap = regime default (8); calibration = data/calib.json.

## A_short_medium  (S = 8,192, chips = 1)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 118), TPOT = 8.83 ms, 906 tok/s, dominant = `linear:hbm`, AI = 7.8 FLOP/B (ridge 295), KV share of HBM bytes = 21%, S* = 30,845 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.49 | 401 | -20.6 | 0.475 | 0.0129 | 0 | linear:hbm |
| HBM | +2 HBM stack | 8 | 1.4 | 138 | -31.8 | 0 | 0.0106 | 0 | linear:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.06 | 263 | 17.1 | 0.475 | 0.00161 | 0 | linear:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | linear:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 8 | 1 | 0 | 187 | 0 | True |
| 25 | +64 MB SRAM (pins KV) | 8 | 1 | 16.4 | 188 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 8 | 1.01 | 32.8 | 190 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 8 | 1.2 | 85.4 | 170 | 0 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack | 8 | 1.41 | 171 | 157 | 0 | True |
| 400 | +512 MB SRAM (pins KV), +2 HBM stack | 8 | 1.44 | 269 | 161 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.061x for 263 mm2 (2.31e-04 speedup/mm2; dAI/mm2 = 1.81e-03, d(AI/ridge)/mm2 = 6.13e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.200x for 69 mm2 (2.90e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 7.68e-05).

## B_long  (S = 131,072, chips = 1)

**Baseline** (BF16 KV, no extras): B = 7 (max feasible 7), TPOT = 32.99 ms, 212 tok/s, dominant = `attn:hbm`, AI = 7.1 FLOP/B (ridge 295), KV share of HBM bytes = 79%, S* = 35,251 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.46 | 401 | -77.8 | 0.293 | 0.011 | 0 | attn:hbm |
| HBM | +2 HBM stack | 8 | 1.44 | 138 | -153 | 0.192 | 0.0105 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 7 | 1.02 | 263 | 108 | 0.11 | 0.000373 | 0 | attn:hbm |
| baseline | baseline | 7 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 7 | 1 | 0 | 797 | 0 | True |
| 25 | +64 MB SRAM (pins weights) | 7 | 1 | 16.4 | 804 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 7 | 1 | 32.8 | 811 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 8 | 1.23 | 85.4 | 705 | 0 | True |
| 200 | +128 MB SRAM (pins weights), +2 HBM stack | 8 | 1.44 | 171 | 654 | 0 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack | 8 | 1.45 | 269 | 682 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.016x for 263 mm2 (5.94e-05 speedup/mm2; dAI/mm2 = 4.19e-04, d(AI/ridge)/mm2 = 1.42e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.233x for 69 mm2 (3.37e-03 speedup/mm2; dAI/mm2 = 2.78e-03, d(AI/ridge)/mm2 = 8.06e-05).

## C_ultra_long  (S = 524,288, chips = 1)

**Baseline** (BF16 KV, no extras): B = 1 (max feasible 1), TPOT = 21.84 ms, 46 tok/s, dominant = `attn:hbm`, AI = 5.1 FLOP/B (ridge 295), KV share of HBM bytes = 68%, S* = 246,757 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 2 | 1.69 | 401 | -802 | 1.06 | 0.012 | 0 | attn:hbm |
| HBM | +2 HBM stack | 2 | 1.67 | 138 | -1.1e+03 | 0.975 | 0.0116 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 1 | 1.02 | 263 | 469 | 0.122 | 0.000412 | 0 | attn:hbm |
| baseline | baseline | 1 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 1 | 1 | 0 | 3.66e+03 | 0 | True |
| 25 | +64 MB SRAM (pins KV) | 1 | 1 | 16.4 | 3.69e+03 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 1 | 1 | 32.8 | 3.72e+03 | 0 | True |
| 100 | +64 MB SRAM (pins weights), +1 HBM stack | 2 | 1.43 | 85.4 | 2.81e+03 | 0 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack | 2 | 1.67 | 171 | 2.6e+03 | 0 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack | 2 | 1.68 | 269 | 2.71e+03 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.024x for 263 mm2 (9.04e-05 speedup/mm2; dAI/mm2 = 4.64e-04, d(AI/ridge)/mm2 = 1.57e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.428x for 69 mm2 (6.20e-03 speedup/mm2; dAI/mm2 = 1.41e-02, d(AI/ridge)/mm2 = 1.08e-04).
