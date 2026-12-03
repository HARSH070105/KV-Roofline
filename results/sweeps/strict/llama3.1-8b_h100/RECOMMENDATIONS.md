# DSE results: llama3.1-8b on h100

Quality source: **measured table data/quality_table.csv**; gate = 1.0%; theta = 1.0; rho = 0.0; batch mode = max; dequant FLOPs/elem = 6.0; attention unit = tensor; quality policy = STRICT (model-attributed, <= native context, unmeasured fails); batch cap = regime default (8); calibration = data/calib.json.

## A_short_medium  (S = 8,192, chips = 1)

**Baseline** (BF16 KV, no extras): B = 8 (max feasible 51), TPOT = 11.65 ms, 687 tok/s, dominant = `linear:hbm`, AI = 6.6 FLOP/B (ridge 295), KV share of HBM bytes = 36%, S* = 14,314 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM+COMP | +1024 MB SRAM (pins KV), +2 HBM stack, KV4g128+R128 | 8 | 2.02 | 401 | -78.4 | 4.46 | 0.0301 | 0.45 | linear:hbm |
| HBM+COMP | +2 HBM stack, KV4g128+R128 | 8 | 1.9 | 138 | -89.1 | 3.81 | 0.027 | 0.45 | linear:hbm |
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 8 | 1.46 | 401 | -24.3 | 0.298 | 0.0103 | 0 | linear:hbm |
| SRAM+COMP | +1024 MB SRAM (pins KV), KV4g128+R128 | 8 | 1.44 | 263 | -42 | 4.46 | 0.0151 | 0.45 | linear:hbm |
| HBM | +2 HBM stack | 8 | 1.4 | 138 | -42 | 0 | 0.0089 | 0 | linear:hbm |
| COMP | KV4g128+R128 | 8 | 1.36 | 0 | -58.2 | 3.81 | 0.0129 | 0.45 | linear:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 8 | 1.05 | 263 | 26.1 | 0.298 | 0.00101 | 0 | linear:hbm |
| baseline | baseline | 8 | 1 | 0 | 0 | 0 | 0 | 0 | linear:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | KV4g128+R128 | 8 | 1.36 | 0 | 188 | 0.45 | True |
| 25 | +64 MB SRAM (pins KV), KV4g128+R128 | 8 | 1.36 | 16.4 | 189 | 0.45 | True |
| 50 | +128 MB SRAM (pins KV), KV4g128+R128 | 8 | 1.37 | 32.8 | 190 | 0.45 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack, KV4g128+R128 | 8 | 1.64 | 85.4 | 170 | 0.45 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack, KV4g128+R128 | 8 | 1.92 | 171 | 158 | 0.45 | True |
| 400 | +512 MB SRAM (pins KV), +2 HBM stack, KV4g128+R128 | 8 | 1.96 | 269 | 162 | 0.45 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.045x for 263 mm2 (1.73e-04 speedup/mm2; dAI/mm2 = 1.14e-03, d(AI/ridge)/mm2 = 3.85e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.200x for 69 mm2 (2.90e-03 speedup/mm2; dAI/mm2 = 0.00e+00, d(AI/ridge)/mm2 = 6.45e-05).

## B_long  (S = 131,072, chips = 1)

**Baseline** (BF16 KV, no extras): B = 3 (max feasible 3), TPOT = 32.88 ms, 91 tok/s, dominant = `attn:hbm`, AI = 3.8 FLOP/B (ridge 295), KV share of HBM bytes = 77%, S* = 38,171 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM+COMP | +1024 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 9.04 | 401 | -1.55e+03 | 4.95 | 0.0286 | 0.66 | linear:hbm |
| HBM+COMP | +2 HBM stack, KV4g64+R128+quest16384 | 8 | 8.72 | 138 | -1.57e+03 | 4.64 | 0.0272 | 0.66 | linear:hbm |
| SRAM+COMP | +1024 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 6.46 | 263 | -1.49e+03 | 4.95 | 0.0168 | 0.66 | linear:hbm |
| COMP | KV4g64+R128+quest16384 | 8 | 6.23 | 0 | -1.52e+03 | 4.64 | 0.0157 | 0.66 | linear:hbm |
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 4 | 1.5 | 401 | -228 | 0.277 | 0.00647 | 0 | attn:hbm |
| HBM | +2 HBM stack | 4 | 1.48 | 138 | -399 | 0.227 | 0.00623 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins KV) | 3 | 1.02 | 263 | 251 | 0.0595 | 0.000202 | 0 | attn:hbm |
| baseline | baseline | 3 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | KV4g64+R128+quest16384 | 8 | 6.23 | 0 | 307 | 0.66 | True |
| 25 | +64 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 6.24 | 16.4 | 309 | 0.66 | True |
| 50 | +128 MB SRAM (pins weights), KV4g64+R128+quest16384 | 8 | 6.25 | 32.8 | 311 | 0.66 | True |
| 100 | +64 MB SRAM (pins weights), +1 HBM stack, KV4g64+R128+quest16384 | 8 | 7.49 | 85.4 | 279 | 0.66 | True |
| 200 | +128 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 8.75 | 171 | 259 | 0.66 | True |
| 400 | +512 MB SRAM (pins weights), +2 HBM stack, KV4g64+R128+quest16384 | 8 | 8.87 | 269 | 268 | 0.66 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins KV) -> speedup 1.016x for 263 mm2 (5.96e-05 speedup/mm2; dAI/mm2 = 2.27e-04, d(AI/ridge)/mm2 = 7.68e-07).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.272x for 69 mm2 (3.94e-03 speedup/mm2; dAI/mm2 = 3.29e-03, d(AI/ridge)/mm2 = 5.07e-05).

## C_ultra_long  (S = 524,288, chips = 2)

**Baseline** (BF16 KV, no extras): B = 1 (max feasible 1), TPOT = 21.00 ms, 48 tok/s, dominant = `attn:hbm`, AI = 3.5 FLOP/B (ridge 295), KV share of HBM bytes = 82%, S* = 114,512 tokens.

### Best gated config per knob family

| family | config | B | speedup | +mm2 | dE mJ/tok | dAI | d(AI/ridge) | quality % | bound |
|---|---|---|---|---|---|---|---|---|---|
| SRAM+HBM | +1024 MB SRAM (pins KV), +2 HBM stack | 2 | 1.56 | 401 | -1.1e+03 | 0.395 | 0.00661 | 0 | attn:hbm |
| HBM | +2 HBM stack | 2 | 1.54 | 138 | -1.72e+03 | 0.343 | 0.00636 | 0 | attn:hbm |
| SRAM | +1024 MB SRAM (pins weights) | 1 | 1.02 | 263 | 896 | 0.0878 | 0.000297 | 0 | attn:hbm |
| baseline | baseline | 1 | 1 | 0 | 0 | 0 | 0 | 0 | attn:hbm |

### Iso-area winners (best tokens/s under an added-area budget, quality-gated)

| budget mm2 | config | B | speedup | used mm2 | mJ/token | quality % | measured? |
|---|---|---|---|---|---|---|---|
| 0 | baseline | 1 | 1 | 0 | 6.95e+03 | 0 | True |
| 25 | +64 MB SRAM (pins KV) | 1 | 1 | 16.4 | 7.01e+03 | 0 | True |
| 50 | +128 MB SRAM (pins KV) | 1 | 1 | 32.8 | 7.07e+03 | 0 | True |
| 100 | +64 MB SRAM (pins KV), +1 HBM stack | 2 | 1.33 | 85.4 | 5.73e+03 | 0 | True |
| 200 | +128 MB SRAM (pins KV), +2 HBM stack | 2 | 1.55 | 171 | 5.31e+03 | 0 | True |
| 400 | +512 MB SRAM (pins KV), +2 HBM stack | 2 | 1.55 | 269 | 5.55e+03 | 0 | True |

* Best single-knob **SRAM** efficiency: +1024 MB SRAM (pins weights) -> speedup 1.025x for 263 mm2 (9.41e-05 speedup/mm2; dAI/mm2 = 3.34e-04, d(AI/ridge)/mm2 = 1.13e-06).
* Best single-knob **HBM** efficiency: +1 HBM stack -> speedup 1.324x for 69 mm2 (4.70e-03 speedup/mm2; dAI/mm2 = 4.97e-03, d(AI/ridge)/mm2 = 5.45e-05).
