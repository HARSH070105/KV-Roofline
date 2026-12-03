# DSE results: llama3-70b on h100

Quality source: **measured table data/quality_table.csv**; gate = 1.0%; theta = 1.0; rho = 0.0; batch mode = max; dequant FLOPs/elem = 6.0; attention unit = tensor; quality policy = STRICT (model-attributed, <= native context, unmeasured fails); batch cap = regime default (8); calibration = data/calib.json.

## A_short_medium  (S = 8,192, chips = 8)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 158), TPOT = 10.79 ms, 742 tok/s, dominant = `linear:hbm`, AI = 8.0 FLOP/B (ridge 295), KV share of HBM bytes = 13%, S* = 53,062 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.42 | 401 | -153 | 0.432 | 0.0129 | 0 | linear:hbm |
| HBM | +2 HBM stack | 8 | 1.36 | 138 | -286 | 0 | 0.0109 | 0 | linear:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.05 | 263 | 186 | 0.432 | 0.00146 | 0 | linear:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | linear:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 8 | 1 | 0 | 1.77e+03 | 0 | True |
| 25 | +64 MB SRAM (pins KV) | 8 | 1 | 16.4 | 1.78e+03 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 8 | 1.01 | 32.8 | 1.79e+03 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 8 | 1.18 | 85.4 | 1.61e+03 | 0 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack | 8 | 1.36 | 171 | 1.5e+03 | 0 | True |
| 400 | +512 MB SRAM (pins KV), +2 HBM stack | 8 | 1.39 | 269 | 1.55e+03 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.049x for 263 mm2 (1.88e-04 speedup/mm2; dAI/mm2 = 1.65e-03, d(AI/ridge)/mm2 = 5.58e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.181x for 69 mm2 (2.62e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 7.88e-05).

## B_long  (S = 131,072, chips = 8)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 9), TPOT = 30.69 ms, 261 tok/s, dominant = `attn:hbm`, AI = 8.1 FLOP/B (ridge 295), KV share of HBM bytes = 71%, S* = 53,062 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.41 | 401 | -363 | 0.139 | 0.0116 | 0 | attn:hbm |
| HBM | +2 HBM stack | 8 | 1.38 | 138 | -860 | 0 | 0.0109 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.02 | 263 | 696 | 0.139 | 0.000472 | 0 | attn:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 8 | 1 | 0 | 5.15e+03 | 0 | True |
| 25 | +64 MB SRAM (pins KV) | 8 | 1 | 16.4 | 5.2e+03 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 8 | 1 | 32.8 | 5.24e+03 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 8 | 1.19 | 85.4 | 4.69e+03 | 0 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack | 8 | 1.39 | 171 | 4.36e+03 | 0 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack | 8 | 1.4 | 269 | 4.54e+03 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.017x for 263 mm2 (6.39e-05 speedup/mm2; dAI/mm2 = 5.30e-04, d(AI/ridge)/mm2 = 1.80e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.193x for 69 mm2 (2.80e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 7.91e-05).

## C_ultra_long  (S = 524,288, chips = 8)

**Baseline** (BF16 KV, no extras): B = 2 (max feasible 2), TPOT = 30.63 ms, 65 tok/s, dominant = `attn:hbm`, AI = 6.3 FLOP/B (ridge 295), KV share of HBM bytes = 71%, S* = 212,248 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 3 | 1.57 | 401 | -3.26e+03 | 0.76 | 0.0122 | 0 | attn:hbm |
| HBM | +2 HBM stack | 3 | 1.55 | 138 | -5.09e+03 | 0.672 | 0.0118 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 2 | 1.02 | 263 | 2.78e+03 | 0.109 | 0.00037 | 0 | attn:hbm |
| baseline | baseline | 2 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 2 | 1 | 0 | 2.04e+04 | 0 | True |
| 25 | +64 MB SRAM (pins weights) | 2 | 1 | 16.4 | 2.06e+04 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 2 | 1 | 32.8 | 2.08e+04 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 3 | 1.33 | 85.4 | 1.68e+04 | 0 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack | 3 | 1.55 | 171 | 1.56e+04 | 0 | True |
| 400 | +512 MB SRAM (pins KV), +2 HBM stack | 3 | 1.56 | 269 | 1.63e+04 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.017x for 263 mm2 (6.40e-05 speedup/mm2; dAI/mm2 = 4.17e-04, d(AI/ridge)/mm2 = 1.41e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.331x for 69 mm2 (4.80e-03 speedup/mm2; dAI/mm2 = 9.73e-03, d(AI/ridge)/mm2 = 1.02e-04).
