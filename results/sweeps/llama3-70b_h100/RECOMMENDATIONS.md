# DSE results: llama3-70b on h100

Quality source: **measured table data/quality_table.csv**; gate = 1.0%; theta = 1.0; rho = 0.0; batch mode = max; dequant FLOPs/elem = 6.0; attention unit = tensor; quality policy = lenient; batch cap = regime default (8); calibration = data/calib.json.

## A_short_medium  (S = 8,192, chips = 8)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 158), TPOT = 10.79 ms, 742 tok/s, dominant = `linear:hbm`, AI = 8.0 FLOP/B (ridge 295), KV share of HBM bytes = 13%, S* = 53,062 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM+COMP | +1024 MB SRAM (pins weights), +2 HBM stack, KV8+R128+streaming4096 | 8 | 1.57 | 401 | -303 | 1.01 | 0.0157 | 0.96 | linear:hbm |
| HBM+COMP | +2 HBM stack, KV8+R128+streaming4096 | 8 | 1.49 | 138 | -417 | 0.501 | 0.0133 | 0.96 | linear:hbm |
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.42 | 401 | -153 | 0.432 | 0.0129 | 0 | linear:hbm |
| HBM | +2 HBM stack | 8 | 1.36 | 138 | -286 | 0 | 0.0109 | 0 | linear:hbm |
| SRAM+COMP | +1024 MB SRAM (pins weights), KV8+R128+streaming4096 | 8 | 1.16 | 263 | 1.58 | 1.01 | 0.00344 | 0.96 | linear:hbm |
| COMP | KV8+R128+streaming4096 | 8 | 1.1 | 0 | -160 | 0.501 | 0.0017 | 0.96 | linear:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.05 | 263 | 186 | 0.432 | 0.00146 | 0 | linear:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | linear:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | KV8+R128+streaming4096 | 8 | 1.1 | 0 | 1.61e+03 | 0.96 | False |
| 25 | +64 MB SRAM (pins KV), KV8+R128+streaming4096 | 8 | 1.1 | 16.4 | 1.62e+03 | 0.96 | False |
| 50 | +128 MB SRAM (pins KV), KV8+R128+streaming4096 | 8 | 1.11 | 32.8 | 1.63e+03 | 0.96 | False |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack, KV8+R128+streaming4096 | 8 | 1.3 | 85.4 | 1.47e+03 | 0.96 | False |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack, KV8+R128+streaming4096 | 8 | 1.5 | 171 | 1.37e+03 | 0.96 | False |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack, KV8+R128+streaming4096 | 8 | 1.53 | 269 | 1.41e+03 | 0.96 | False |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.049x for 263 mm2 (1.88e-04 speedup/mm2; dAI/mm2 = 1.65e-03, d(AI/ridge)/mm2 = 5.58e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.181x for 69 mm2 (2.62e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 7.88e-05).

## B_long  (S = 131,072, chips = 8)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 9), TPOT = 30.69 ms, 261 tok/s, dominant = `attn:hbm`, AI = 8.1 FLOP/B (ridge 295), KV share of HBM bytes = 71%, S* = 53,062 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM+COMP | +1024 MB SRAM (pins weights), +2 HBM stack, KV16+quest4096 | 8 | 3.8 | 401 | -3.44e+03 | -0.693 | 0.00763 | 0.88 | linear:hbm |
| HBM+COMP | +2 HBM stack, KV16+quest4096 | 8 | 3.64 | 138 | -3.58e+03 | -1.05 | 0.00596 | 0.88 | linear:hbm |
| SRAM+COMP | +1024 MB SRAM (pins weights), KV16+quest4096 | 8 | 2.8 | 263 | -3.07e+03 | -0.693 | -0.00235 | 0.88 | linear:hbm |
| COMP | KV16+quest4096 | 8 | 2.68 | 0 | -3.28e+03 | -1.05 | -0.00354 | 0.88 | linear:hbm |
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.41 | 401 | -363 | 0.139 | 0.0116 | 0 | attn:hbm |
| HBM | +2 HBM stack | 8 | 1.38 | 138 | -860 | 0 | 0.0109 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.02 | 263 | 696 | 0.139 | 0.000472 | 0 | attn:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | KV16+quest4096 | 8 | 2.68 | 0 | 1.88e+03 | 0.88 | True |
| 25 | +64 MB SRAM (pins weights), KV16+quest4096 | 8 | 2.69 | 16.4 | 1.89e+03 | 0.88 | True |
| 50 | +128 MB SRAM (pins weights), KV16+quest4096 | 8 | 2.7 | 32.8 | 1.9e+03 | 0.88 | True |
| 100 | +64 MB SRAM (pins weights), +1 HBM stack, KV16+quest4096 | 8 | 3.18 | 85.4 | 1.71e+03 | 0.88 | True |
| 200 | +128 MB SRAM (pins weights), +2 HBM stack, KV16+quest4096 | 8 | 3.66 | 171 | 1.59e+03 | 0.88 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack, KV16+quest4096 | 8 | 3.72 | 269 | 1.64e+03 | 0.88 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.017x for 263 mm2 (6.39e-05 speedup/mm2; dAI/mm2 = 5.30e-04, d(AI/ridge)/mm2 = 1.80e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.193x for 69 mm2 (2.80e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 7.91e-05).

## C_ultra_long  (S = 524,288, chips = 8)

**Baseline** (BF16 KV, no extras): B = 2 (max feasible 2), TPOT = 30.63 ms, 65 tok/s, dominant = `attn:hbm`, AI = 6.3 FLOP/B (ridge 295), KV share of HBM bytes = 71%, S* = 212,248 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM+COMP | +1024 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 11.2 | 401 | -1.81e+04 | 0.607 | 0.0115 | 0.89 | linear:hbm |
| HBM+COMP | +2 HBM stack, KV4g64+R128+quest16384 | 8 | 10.8 | 138 | -1.83e+04 | 0.368 | 0.0103 | 0.89 | linear:hbm |
| SRAM+COMP | +1024 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 8.16 | 263 | -1.76e+04 | 0.607 | 0.00206 | 0.89 | linear:hbm |
| COMP | KV4g64+R128+quest16384 | 8 | 7.89 | 0 | -1.79e+04 | 0.368 | 0.00124 | 0.89 | linear:hbm |
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 3 | 1.57 | 401 | -3.26e+03 | 0.76 | 0.0122 | 0 | attn:hbm |
| HBM | +2 HBM stack | 3 | 1.55 | 138 | -5.09e+03 | 0.672 | 0.0118 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 2 | 1.02 | 263 | 2.78e+03 | 0.109 | 0.00037 | 0 | attn:hbm |
| baseline | baseline | 2 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | KV4g64+R128+quest16384 | 8 | 7.89 | 0 | 2.58e+03 | 0.89 | True |
| 25 | +64 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 7.91 | 16.4 | 2.6e+03 | 0.89 | True |
| 50 | +128 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 7.92 | 32.8 | 2.62e+03 | 0.89 | True |
| 100 | +64 MB SRAM (pins weights), +1 HBM stack, KV4g64+R128+quest16384 | 8 | 9.38 | 85.4 | 2.35e+03 | 0.89 | True |
| 200 | +128 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 10.8 | 171 | 2.19e+03 | 0.89 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 11 | 269 | 2.27e+03 | 0.89 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.017x for 263 mm2 (6.40e-05 speedup/mm2; dAI/mm2 = 4.17e-04, d(AI/ridge)/mm2 = 1.41e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.331x for 69 mm2 (4.80e-03 speedup/mm2; dAI/mm2 = 9.73e-03, d(AI/ridge)/mm2 = 1.02e-04).
