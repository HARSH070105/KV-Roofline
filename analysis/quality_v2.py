#!/usr/bin/env python3
"""Analyse the per-model measured quality table (data/quality_table_v2.csv).

  python analysis/quality_v2.py

* gate decisions with uncertainty: PASS (upper 95% CI <= gate), FAIL (lower CI > gate), or UNRESOLVED
* comparison with the original, unattributed table (data/quality_table.csv) at the same context
* cross-model spread of the same knob (is one table valid for all models?)
Outputs: results/quality/quality_v2_*.csv, quality_v2_summary.json; docs/figures/fig_quality_v2.pdf
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = os.path.join(ROOT, "docs", "figures")
OUT = os.path.join(ROOT, "results", "quality")
os.makedirs(OUT, exist_ok=True)
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#d6336c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.axisbelow": True,
})
COL = {"qwen2.5-0.5b": S1, "qwen2.5-1.5b": S2, "qwen2.5-3b": S3, "smollm2-1.7b": S4, "tinyllama-1.1b": S5}
GATE = 1.0


def label(r):
    q = "BF16" if r.kv_bits == 16 else ("FP8" if (r.kv_bits == 8 and r.group == 0) else f"INT{r.kv_bits} g{r.group}")
    if r.evict_policy == "none":
        return q
    ev = f"{'Stream' if r.evict_policy == 'streaming' else 'Quest'}-{r.evict_budget // 1024}k"
    return ev if q == "BF16" else f"{q}+{ev}"


def main():
    q = pd.read_csv(os.path.join(ROOT, "data", "quality_table_v2.csv"))
    q = q[q.source == "measured"].copy()
    q["config"] = [label(r) for r in q.itertuples()]
    q["setting"] = q.model + " / " + q.dataset + " " + (q.context // 1024).astype(str) + "k"
    q["gate"] = np.where(q.ci_hi <= GATE, "PASS", np.where(q.ci_lo > GATE, "FAIL", "UNRESOLVED"))
    q.to_csv(os.path.join(OUT, "quality_v2_gate.csv"), index=False)

    piv = q.pivot_table(index="config", columns="setting", values="delta_pct")
    order = q.groupby("config").delta_pct.median().sort_values().index
    piv = piv.loc[order]
    piv.round(3).to_csv(os.path.join(OUT, "quality_v2_pivot.csv"))

    # original table at the same knobs and context
    old = pd.read_csv(os.path.join(ROOT, "data", "quality_table.csv"))
    old["evict_budget"] = old.evict_budget.fillna(0).astype(int)
    old["group"] = old.group.fillna(0).astype(int)
    cmp_rows = []
    for r in q.itertuples():
        m = old[(old.kv_bits == r.kv_bits) & (old.group == r.group) & (old.evict_policy == r.evict_policy)
                & (old.evict_budget == r.evict_budget) & (old.context == r.context)]
        if len(m):
            cmp_rows.append(dict(model=r.model, dataset=r.dataset, context=r.context, config=r.config,
                                 measured=r.delta_pct, ci_lo=r.ci_lo, ci_hi=r.ci_hi, original=float(m.delta_pct.iloc[0])))
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(os.path.join(OUT, "quality_v2_vs_original.csv"), index=False)

    spread = q[q.evict_policy.isin(["none", "streaming", "quest"])].groupby(["config", "context"]).delta_pct.agg(
        ["min", "max", "count"]).reset_index()
    spread["ratio_max_min"] = spread["max"] / spread["min"].where(spread["min"] > 0.01)
    spread.to_csv(os.path.join(OUT, "quality_v2_spread.csv"), index=False)

    s = {"rows": int(len(q)), "settings": sorted(q.setting.unique()),
         "gate_counts": q.gate.value_counts().to_dict(),
         "pass_by_setting": q[q.gate == "PASS"].groupby("setting").config.apply(list).to_dict(),
         "int4_g64": q[q.config == "INT4 g64"].set_index("setting").delta_pct.round(3).to_dict(),
         "int4_g64_quest4k": q[q.config == "INT4 g64+Quest-4k"].set_index("setting").delta_pct.round(3).to_dict(),
         "fp8": q[q.config == "FP8"].set_index("setting").delta_pct.round(3).to_dict(),
         "vs_original": (cmp.groupby("config").apply(lambda g: dict(original=float(g.original.iloc[0]),
                                                                    measured_min=float(g.measured.min()),
                                                                    measured_max=float(g.measured.max())))
                         .to_dict() if len(cmp) else {})}
    json.dump(s, open(os.path.join(OUT, "quality_v2_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(s, indent=1, default=float))

    # figure: delta with CI per config, one marker per setting (log-ish y via symlog)
    cnt = q.groupby("config").setting.nunique()
    cfgs = [c for c in order if c != "BF16" and cnt.get(c, 0) >= 3]      # knobs measured in >= 3 settings
    settings = sorted(q.setting.unique())
    fig, a = plt.subplots(figsize=(10.5, 3.9))
    w = 0.8 / max(1, len(settings))
    for j, st in enumerate(settings):
        d = q[q.setting == st].set_index("config")
        xs, ys, lo, hi = [], [], [], []
        for i, c in enumerate(cfgs):
            if c in d.index:
                r = d.loc[c]
                xs.append(i - 0.4 + w * (j + 0.5))
                ys.append(r.delta_pct)
                lo.append(r.delta_pct - r.ci_lo)
                hi.append(r.ci_hi - r.delta_pct)
        m = st.split(" / ")[0]
        a.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=3.5, color=COL.get(m, INK2), elinewidth=1,
                   label=st, mfc="white" if "wikitext" in st else COL.get(m, INK2))
    a.axhline(GATE, color=INK, lw=1, ls="--")
    a.text(len(cfgs) - 0.5, GATE * 1.15, "1% gate", fontsize=7, ha="right")
    a.set_yscale("symlog", linthresh=0.1)
    a.set_ylim(-0.15, 300)
    a.set_xticks(range(len(cfgs)))
    a.set_xticklabels(cfgs, rotation=30, ha="right", fontsize=8)
    a.set_ylabel("perplexity change (%), 95% CI")
    a.set_title("Measured KV-compression quality per model, 95% CI (open markers: WikiText-2)")
    a.legend(fontsize=6.5, ncol=2, loc="upper left")
    for ext in ("pdf",):
        fig.savefig(os.path.join(FIG, f"fig_quality_v2.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    main()
