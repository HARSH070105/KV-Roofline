# DSE results: llama3.1-8b on h100

Quality source: **measured table data/quality_table.csv**; gate = 1.0%; theta = 1.0; rho = 0.0; batch mode = max; dequant FLOPs/elem = 6.0; attention unit = tensor; quality policy = lenient; batch cap = regime default (8); calibration = data/calib_split.json.

## A_short_medium  (S = 8,192, chips = 1)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 51), TPOT = 11.96 ms, 669 tok/s, dominant = `attn:hbm`, AI = 6.6 FLOP/B (ridge 295), KV share of HBM bytes = 36%, S* = 14,314 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM+COMP | +1024 MB SRAM (pins KV), +2 HBM stack, KV8+R128+streaming4096 | 8 | 2.49 | 401 | -102 | 2.71 | 0.0217 | 0.96 | linear:hbm |
| HBM+COMP | +2 HBM stack, KV8+R128+streaming4096 | 8 | 2.25 | 138 | -107 | 2.15 | 0.0191 | 0.96 | linear:hbm |
| SRAM+COMP | +1024 MB SRAM (pins KV), KV8+R128+streaming4096 | 8 | 1.78 | 263 | -71.2 | 2.71 | 0.00917 | 0.96 | linear:hbm |
| COMP | KV8+R128+streaming4096 | 8 | 1.61 | 0 | -80.3 | 2.15 | 0.00729 | 0.96 | linear:hbm |
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.49 | 401 | -27.2 | 0.298 | 0.0103 | 0 | linear:hbm |
| HBM | +2 HBM stack | 8 | 1.4 | 138 | -43.1 | 0 | 0.0089 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.06 | 263 | 23.6 | 0.298 | 0.00101 | 0 | linear:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | KV8+R128+streaming4096 | 8 | 1.61 | 0 | 169 | 0.96 | False |
| 25 | +64 MB SRAM (pins KV), KV8+R128+streaming4096 | 8 | 1.62 | 16.4 | 170 | 0.96 | False |
| 50 | +128 MB SRAM (pins KV), KV8+R128+streaming4096 | 8 | 1.63 | 32.8 | 171 | 0.96 | False |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack, KV8+R128+streaming4096 | 8 | 1.94 | 85.4 | 154 | 0.96 | False |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack, KV8+R128+streaming4096 | 8 | 2.28 | 171 | 143 | 0.96 | False |
| 400 | +512 MB SRAM (pins KV), +2 HBM stack, KV8+R128+streaming4096 | 8 | 2.37 | 269 | 146 | 0.96 | False |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.065x for 263 mm2 (2.46e-04 speedup/mm2; dAI/mm2 = 1.14e-03, d(AI/ridge)/mm2 = 3.85e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.200x for 69 mm2 (2.90e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 6.45e-05).

## B_long  (S = 131,072, chips = 1)

**Baseline** (BF16 KV, no extras): B = 3 (max feasible 3), TPOT = 42.40 ms, 71 tok/s, dominant = `attn:hbm`, AI = 3.8 FLOP/B (ridge 295), KV share of HBM bytes = 77%, S* = 38,171 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM+COMP | +1024 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 10.5 | 401 | -1.85e+03 | 4.95 | 0.0286 | 0.66 | attn:hbm |
| HBM+COMP | +2 HBM stack, KV4g64+R128+quest16384 | 8 | 10.2 | 138 | -1.88e+03 | 4.64 | 0.0272 | 0.66 | attn:hbm |
| SRAM+COMP | +1024 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 7.51 | 263 | -1.78e+03 | 4.95 | 0.0168 | 0.66 | attn:hbm |
| COMP | KV4g64+R128+quest16384 | 8 | 7.31 | 0 | -1.82e+03 | 4.64 | 0.0157 | 0.66 | attn:hbm |
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 4 | 1.47 | 401 | -255 | 0.277 | 0.00647 | 0 | attn:hbm |
| HBM | +2 HBM stack | 4 | 1.45 | 138 | -482 | 0.227 | 0.00623 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 3 | 1.02 | 263 | 323 | 0.0595 | 0.000202 | 0 | attn:hbm |
| baseline | baseline | 3 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | KV4g64+R128+quest16384 | 8 | 7.31 | 0 | 324 | 0.66 | True |
| 25 | +64 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 7.32 | 16.4 | 327 | 0.66 | True |
| 50 | +128 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 7.34 | 32.8 | 329 | 0.66 | True |
| 100 | +64 MB SRAM (pins weights), +1 HBM stack, KV4g64+R128+quest16384 | 8 | 8.79 | 85.4 | 294 | 0.66 | True |
| 200 | +128 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 10.3 | 171 | 272 | 0.66 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 10.4 | 269 | 282 | 0.66 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.017x for 263 mm2 (6.63e-05 speedup/mm2; dAI/mm2 = 2.27e-04, d(AI/ridge)/mm2 = 7.68e-07).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.243x for 69 mm2 (3.52e-03 speedup/mm2; dAI/mm2 = 3.29e-03, d(AI/ridge)/mm2 = 5.07e-05).

## C_ultra_long  (S = 524,288, chips = 2)

**Baseline** (BF16 KV, no extras): B = 1 (max feasible 1), TPOT = 27.60 ms, 36 tok/s, dominant = `attn:hbm`, AI = 3.5 FLOP/B (ridge 295), KV share of HBM bytes = 82%, S* = 114,512 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM+COMP | +1024 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 18.3 | 401 | -7.68e+03 | 1.11 | 0.01 | 0.89 | attn:hbm |
| HBM+COMP | +2 HBM stack, KV4g64+R128+quest16384 | 8 | 17.8 | 138 | -7.75e+03 | 0.94 | 0.0092 | 0.89 | attn:hbm |
| SRAM+COMP | +1024 MB SRAM (pins weights), KV4g64+R128+quest16384 | 6 | 12.4 | 263 | -7.49e+03 | 0.763 | 0.00259 | 0.89 | attn:hbm |
| COMP | KV4g64+R128+quest16384 | 6 | 12.1 | 0 | -7.58e+03 | 0.567 | 0.00192 | 0.89 | attn:hbm |
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 2 | 1.5 | 401 | -1.19e+03 | 0.395 | 0.00661 | 0 | attn:hbm |
| HBM | +2 HBM stack | 2 | 1.48 | 138 | -2.05e+03 | 0.343 | 0.00636 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 1 | 1.03 | 263 | 1.18e+03 | 0.0878 | 0.000297 | 0 | attn:hbm |
| baseline | baseline | 1 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | KV4g64+R128+quest16384 | 6 | 12.1 | 0 | 710 | 0.89 | True |
| 25 | +64 MB SRAM (pins weights), KV4g64+R128+quest16384 | 6 | 12.1 | 16.4 | 716 | 0.89 | True |
| 50 | +128 MB SRAM (pins weights), KV4g64+R128+quest16384 | 6 | 12.1 | 32.8 | 722 | 0.89 | True |
| 100 | +64 MB SRAM (pins weights), +1 HBM stack, KV4g64+R128+quest16384 | 8 | 15.4 | 85.4 | 597 | 0.89 | True |
| 200 | +128 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 17.9 | 171 | 550 | 0.89 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 18.1 | 269 | 574 | 0.89 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.027x for 263 mm2 (1.03e-04 speedup/mm2; dAI/mm2 = 3.34e-04, d(AI/ridge)/mm2 = 1.13e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.273x for 69 mm2 (3.96e-03 speedup/mm2; dAI/mm2 = 4.97e-03, d(AI/ridge)/mm2 = 5.45e-05).
