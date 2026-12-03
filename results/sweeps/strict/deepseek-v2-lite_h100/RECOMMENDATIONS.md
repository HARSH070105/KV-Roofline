# DSE results: deepseek-v2-lite on h100

Quality source: **measured table data/quality_table.csv**; gate = 1.0%; theta = 1.0; rho = 0.0; batch mode = max; dequant FLOPs/elem = 6.0; attention unit = tensor; quality policy = STRICT (model-attributed, <= native context, unmeasured fails); batch cap = regime default (8); calibration = data/calib.json.

## A_short_medium  (S = 8,192, chips = 1)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 155), TPOT = 9.83 ms, 814 tok/s, dominant = `linear:hbm`, AI = 5.1 FLOP/B (ridge 295), KV share of HBM bytes = 10%, S* = 71,864 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.48 | 401 | -21.9 | 0.275 | 0.00818 | 0 | linear:hbm |
| HBM | +2 HBM stack | 8 | 1.4 | 138 | -35.4 | 0 | 0.00687 | 0 | linear:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.05 | 263 | 20.2 | 0.275 | 0.000933 | 0 | linear:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | linear:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 8 | 1 | 0 | 206 | 0 | True |
| 25 | +64 MB SRAM (pins KV) | 8 | 1 | 16.4 | 207 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 8 | 1.01 | 32.8 | 209 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 8 | 1.2 | 85.4 | 186 | 0 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack | 8 | 1.41 | 171 | 172 | 0 | True |
| 400 | +512 MB SRAM (pins KV), +2 HBM stack | 8 | 1.44 | 269 | 178 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.054x for 263 mm2 (2.07e-04 speedup/mm2; dAI/mm2 = 1.05e-03, d(AI/ridge)/mm2 = 3.55e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.200x for 69 mm2 (2.90e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 4.98e-05).

## B_long  (S = 131,072, chips = 1)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 9), TPOT = 24.95 ms, 321 tok/s, dominant = `attn:hbm`, AI = 20.4 FLOP/B (ridge 295), KV share of HBM bytes = 65%, S* = 71,864 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.43 | 401 | -41.8 | 0.422 | 0.0296 | 0 | attn:hbm |
| HBM | +2 HBM stack | 8 | 1.4 | 138 | -89.9 | 0 | 0.0276 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.02 | 263 | 68.6 | 0.422 | 0.00143 | 0 | attn:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 8 | 1 | 0 | 557 | 0 | True |
| 25 | +64 MB SRAM (pins KV) | 8 | 1 | 16.4 | 561 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 8 | 1 | 32.8 | 566 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 8 | 1.2 | 85.4 | 508 | 0 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack | 8 | 1.4 | 171 | 473 | 0 | True |
| 400 | +512 MB SRAM (pins KV), +2 HBM stack | 8 | 1.41 | 269 | 491 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.021x for 263 mm2 (7.89e-05 speedup/mm2; dAI/mm2 = 1.61e-03, d(AI/ridge)/mm2 = 5.44e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.200x for 69 mm2 (2.90e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 2.00e-04).

## C_ultra_long  (S = 524,288, chips = 1)

**Baseline** (BF16 KV, no extras): B = 2 (max feasible 2), TPOT = 19.73 ms, 101 tok/s, dominant = `attn:hbm`, AI = 25.0 FLOP/B (ridge 295), KV share of HBM bytes = 82%, S* = 117,925 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 4 | 1.48 | 401 | -180 | 1.35 | 0.0403 | 0 | attn:hbm |
| HBM | +2 HBM stack | 4 | 1.46 | 138 | -336 | 1 | 0.0386 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 2 | 1.03 | 263 | 208 | 0.658 | 0.00223 | 0 | attn:hbm |
| baseline | baseline | 2 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 2 | 1 | 0 | 1.79e+03 | 0 | True |
| 25 | +64 MB SRAM (pins KV) | 2 | 1 | 16.4 | 1.81e+03 | 0 | True |
| 50 | +128 MB SRAM (pins weights) | 2 | 1 | 32.8 | 1.82e+03 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 3 | 1.23 | 85.4 | 1.61e+03 | 0 | True |
| 200 | +128 MB SRAM (pins weights), +2 HBM stack | 4 | 1.46 | 171 | 1.48e+03 | 0 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack | 4 | 1.47 | 269 | 1.54e+03 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.026x for 263 mm2 (1.00e-04 speedup/mm2; dAI/mm2 = 2.51e-03, d(AI/ridge)/mm2 = 8.49e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.229x for 69 mm2 (3.32e-03 speedup/mm2; dAI/mm2 = 8.88e-03, d(AI/ridge)/mm2 = 2.82e-04).
