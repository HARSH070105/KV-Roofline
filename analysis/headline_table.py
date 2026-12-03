#!/usr/bin/env python3
"""Headline configurations for LLaMA-3.1-8B on H100, read from the DSE sweeps (results/sweeps/llama3.1-8b_h100/).

  python analysis/headline_table.py

For each context regime it reports the best single-lever options (SRAM, HBM) and the two compression options the
report quotes: the "safe" one (INT8 KV, measured within the 1% gate on all 5 models of data/quality_table_v2.csv)
and the "aggressive" one (INT4 g64 KV, borderline on measured quality: +0.7 to +1.8%), each with Quest-16k at
long context, at 0 and +2 HBM stacks. Output: results/report/headline_configs.csv
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results", "sweeps", "llama3.1-8b_h100")
OUT = os.path.join(ROOT, "results", "report", "headline_configs.csv")
REGIMES = {"A_short_medium": "8k", "B_long": "128k", "C_ultra_long": "512k"}


def pick(d, label, quality_note, **kw):
    m = pd.Series(True, index=d.index)
    for k, v in kw.items():
        m &= d[k] == v
    s = d[m].sort_values("speedup")
    if not len(s):
        return None
    r = s.iloc[-1]
    return dict(option=label, config=r.config, B=int(r.B), speedup=round(float(r.speedup), 2),
                area_mm2=round(float(r.area_added_mm2)), tpot_ms=round(float(r.tpot_ms), 2),
                energy_mj_tok=round(float(r.energy_mj_per_token), 1), quality=quality_note)


def main():
    rows = []
    for reg, ctx in REGIMES.items():
        d = pd.read_csv(os.path.join(RES, f"{reg}_sweep.csv"))
        d = d[d.feasible == True]  # noqa: E712
        long = reg != "A_short_medium"
        ev = dict(evict_policy="quest", evict_budget=16384) if long else dict(evict_policy="none")
        cand = [
            pick(d, "SRAM +1 GB", "none needed", kv_bits=16, evict_policy="none", hbm_extra_stacks=0, sram_extra_mb=1024),
            pick(d, "HBM +2 stacks", "none needed", kv_bits=16, evict_policy="none", hbm_extra_stacks=2, sram_extra_mb=0),
        ]
        for st in (0, 2):
            cand.append(pick(d, f"INT8 KV{' + Quest-16k' if long else ''}{' + 2 stacks' if st else ''}",
                             "INT8 measured safe" + ("; Quest-16k at this context not measured" if long else ""),
                             kv_bits=8, group=0, hbm_extra_stacks=st, sram_extra_mb=0, **ev))
            cand.append(pick(d, f"INT4 g64 KV{' + Quest-16k' if long else ''}{' + 2 stacks' if st else ''}",
                             "INT4 borderline (+0.7 to +1.8% measured)",
                             kv_bits=4, group=64, hbm_extra_stacks=st, sram_extra_mb=0, **ev))
        for c in cand:
            if c:
                rows.append(dict(context=ctx, **c))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
