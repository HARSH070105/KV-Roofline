#!/usr/bin/env python3
"""Export the design sweeps to docs/data/sweep.json for the interactive explorer on the project page.

  python analysis/export_site_data.py

Keeps feasible designs with a quality delta of at most 3% (the explorer's gate options go up to 2%).
Row layout: see COLS. All numbers come straight from results/sweeps/<model>_h100/<regime>_sweep.csv.
"""
import json
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODELS = ["llama3.1-8b", "qwen2.5-7b", "deepseek-v2-lite", "llama3-70b"]
REGIMES = {"A_short_medium": "8k", "B_long": "128k", "C_ultra_long": "512k"}
EVICT = {"none": 0, "streaming": 1, "quest": 2}
COLS = ["sram_mb", "stacks", "kv_bits", "group", "evict", "budget", "B", "speedup", "area_mm2", "tok_s",
        "mj_per_tok", "q_delta_pct", "q_measured"]

out = {"cols": COLS, "evict": ["none", "StreamingLLM", "Quest"], "rows": {}, "base": {}}
n = 0
for m in MODELS:
    out["rows"][m], out["base"][m] = {}, {}
    for reg, ctx in REGIMES.items():
        d = pd.read_csv(os.path.join(ROOT, "results", "sweeps", f"{m}_h100", f"{reg}_sweep.csv"))
        d = d[(d.feasible == True) & (d.quality_delta_pct <= 3.0)]  # noqa: E712
        b = d[d.family == "baseline"].iloc[0]
        out["base"][m][ctx] = dict(tok_s=round(float(b.tokens_per_s), 1), B=int(b.B), mj=round(float(b.energy_mj_per_token), 1),
                                   n_chips=int(b.n_chips))
        out["rows"][m][ctx] = [
            [int(r.sram_extra_mb), int(r.hbm_extra_stacks), int(r.kv_bits), int(r.group), EVICT[r.evict_policy],
             int(r.evict_budget), int(r.B), round(float(r.speedup), 3), round(float(r.area_added_mm2), 1),
             round(float(r.tokens_per_s), 1), round(float(r.energy_mj_per_token), 1), round(float(r.quality_delta_pct), 3),
             int(bool(r.quality_measured))] for r in d.itertuples()]
        n += len(out["rows"][m][ctx])
path = os.path.join(ROOT, "docs", "data", "sweep.json")
os.makedirs(os.path.dirname(path), exist_ok=True)
json.dump(out, open(path, "w"), separators=(",", ":"))
print(f"{n} designs -> {path} ({os.path.getsize(path) / 1e6:.2f} MB)")
