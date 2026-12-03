#!/usr/bin/env python3
"""Verify the closed-form design laws (kvroofline/laws.py) against the full engine on every DSE row.

  python analysis/closed_form.py

For 4 models x 3 regimes x 3 calibrations (ideal, global, split) it regenerates the DSE sweeps and checks
  L1  SRAM ceiling      : no row may beat t/(t - dC/(eta_min BW)), nor the configuration-independent
                          weights-only ceiling 1/(1 - dC*eta_lin/(eta_min*(W - C_base)))
  L2  byte-Amdahl law   : closed-form speedup of every compression / HBM / co-design row vs the engine
  L3  regime boundary   : closed-form switch context S_sw vs the engine's numerical crossing (bisection)
Outputs
  results/laws/laws_l1_sram.csv, laws_l2_amdahl.csv, laws_l3_switch.csv, laws_summary.json
  docs/figures/fig_laws_sram.{png,pdf}, fig_laws_amdahl.{png,pdf}, fig_laws_switch.{png,pdf}
"""
from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kvroofline import Compression, evaluate, get_hw, get_model  # noqa: E402
from kvroofline.dse import DEFAULT_REGIMES, Grid, sweep  # noqa: E402
from kvroofline.engine import Calibration  # noqa: E402
from kvroofline.hardware import MB  # noqa: E402
from kvroofline.laws import (kappa_critical, predict_speedup, read_ratio, step_terms,  # noqa: E402
                             switch_context)

FIG = os.path.join(ROOT, "docs", "figures")
OUT = os.path.join(ROOT, "results", "laws")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.axisbelow": True,
})


def save(fig, name):
    for ext in ("pdf",):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)


CALIBS = {
    "ideal": Calibration(),
    "global": Calibration(**json.load(open(os.path.join(ROOT, "data", "calib.json")))),
    "split": Calibration(**json.load(open(os.path.join(ROOT, "data", "calib_split.json")))),
}
MODELS = ["llama3.1-8b", "qwen2.5-7b", "deepseek-v2-lite", "llama3-70b"]


def chips_for(model: str, regime: str) -> int:
    if model == "llama3-70b":
        return 8
    if model == "llama3.1-8b" and regime.startswith("C"):
        return 2
    return 1


def comp_of(r) -> Compression:
    bits = int(r.kv_bits)
    return Compression(kv_bits=bits, group=int(r.group), residual=128 if bits < 16 else 0,
                       evict_policy=r.evict_policy, evict_budget=(int(r.evict_budget) or None))


def run_sweeps():
    frames = []
    for m in MODELS:
        model = get_model(m)
        for reg in DEFAULT_REGIMES:
            n = chips_for(m, reg.name)
            base = get_hw("h100", n_chips=n)
            for cname, cal in CALIBS.items():
                try:
                    df = sweep(model, base, reg, Grid(), calib=cal)
                except RuntimeError:
                    continue
                df["calib"], df["n"] = cname, n
                frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------- L1
def check_l1(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "regime", "calib", "hbm_extra_stacks", "comp", "sram_kv_frac"]
    base = df[df.sram_extra_mb == 0].set_index(keys)
    rows = []
    for _, r in df[df.sram_extra_mb > 0].iterrows():
        b = base.loc[tuple(r[k] for k in keys)]
        cal = CALIBS[r.calib]
        model = get_model(r.model)
        hw = get_hw("h100", n_chips=int(r.n), hbm_stacks=5 + int(r.hbm_extra_stacks))
        eta_min = min(cal.bw_eff, cal.attn_bw_eff)
        dC = r.sram_extra_mb * MB
        t0 = b.t_step_ms * 1e-3
        ratio = b.t_step_ms / r.t_step_ms                       # speedup from the extra SRAM (same batch)
        bound_cfg = t0 / (t0 - dC / (eta_min * hw.hbm_bw))
        W = model.weight_params_read(int(r.B)) * 2.0 / hw.n_chips + cal.hbm_overhead_gb * 1e9
        Wx = W - get_hw("h100").sram_pin_mb * MB                 # weight bytes still on HBM with the base pin
        x = dC * cal.bw_eff / (eta_min * Wx)
        ceil = 1 / (1 - x)
        rows.append(dict(model=r.model, regime=r.regime, calib=r.calib, comp=r.comp, stacks=r.hbm_extra_stacks,
                         sram_mb=r.sram_extra_mb, kv_frac=r.sram_kv_frac, B=r.B, same_B=int(r.B) == int(b.B),
                         speedup_sram=ratio, bound_cfg=bound_cfg, ceiling=ceil))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- L2
def check_l2(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.sram_extra_mb == 0) & (df.sram_kv_frac == 1.0)]
    rows = []
    for _, r in d.iterrows():
        model = get_model(r.model)
        base = get_hw("h100", n_chips=int(r.n))
        reg = next(x for x in DEFAULT_REGIMES if x.name == r.regime)
        p = predict_speedup(model, base, reg.S, reg.B, comp_of(r), int(r.hbm_extra_stacks), CALIBS[r.calib])
        rows.append(dict(model=r.model, regime=r.regime, calib=r.calib, comp=r.comp, stacks=r.hbm_extra_stacks,
                         family=r.family, B=r.B, dominant=r.dominant, bind_attn=r.bind_attn, engine=r.speedup, closed=p,
                         err=(p - r.speedup) / r.speedup))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- L3
SWITCH_COMPS = {"FP8": Compression(kv_bits=8, group=0, residual=128),
                "INT4 g128": Compression(kv_bits=4, group=128, residual=128),
                "INT4 g64": Compression(kv_bits=4, group=64, residual=128),
                "INT2 g64": Compression(kv_bits=2, group=64, residual=128)}


def engine_switch(model, hw, B, comp, k, cal, lo=256, hi=8_388_608):
    hwk = hw.with_(hbm_stacks=hw.hbm_stacks + k)

    def f(S):
        S = int(S)
        return evaluate(model, hw, S, B, comp, calib=cal)["tokens_per_s"] - \
            evaluate(model, hwk, S, B, Compression(), calib=cal)["tokens_per_s"]
    if f(lo) > 0:
        return float(lo)
    if f(hi) < 0:
        return float("inf")
    for _ in range(60):
        mid = math.sqrt(lo * hi)   # bisection in log S
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return math.sqrt(lo * hi)


def check_l3() -> pd.DataFrame:
    rows = []
    for m in ["llama2-7b", "llama3.1-8b", "qwen2.5-7b", "deepseek-v2-lite"]:
        model = get_model(m)
        hw = get_hw("h100")
        for B in (1, 8):
            for cname in ("global", "split"):
                cal = CALIBS[cname]
                for lab, comp in SWITCH_COMPS.items():
                    for k in (1, 2):
                        sc = switch_context(model, hw, B, comp, k, cal)
                        se = engine_switch(model, hw, B, comp, k, cal)
                        rows.append(dict(model=m, B=B, calib=cname, comp=lab, k=k,
                                         r=read_ratio(model, 32768, comp), kappa_c=kappa_critical(5, k, read_ratio(model, 32768, comp)),
                                         S_closed=sc, S_engine=se,
                                         err=(sc - se) / se if np.isfinite(se) and np.isfinite(sc) else
                                         (0.0 if (np.isinf(se) and np.isinf(sc)) else np.nan)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- figures
def figs(l1, l2, l3):
    # L1: achieved SRAM speedup vs configuration-independent ceiling
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    a = ax[0]
    for lab, col, mk in (("ideal", S1, "o"), ("global", S2, "s"), ("split", S3, "^")):
        d = l1[l1.calib == lab]
        a.scatter(d.ceiling, d.speedup_sram, s=8, color=col, marker=mk, alpha=0.5, label=f"{lab} calibration")
    lim = [1, max(l1.ceiling.max(), l1.speedup_sram.max()) * 1.02]
    a.plot(lim, lim, color=INK2, lw=1, ls="--", label="ceiling (y = x)")
    a.set_xlabel("closed-form ceiling $1/(1-\\Delta C\\,\\eta_{lin}/(\\eta_{min}W))$")
    a.set_ylabel("engine speedup from extra SRAM")
    a.set_title(f"L1: {len(l1):,} SRAM configurations, {int((l1.speedup_sram > l1.ceiling * (1 + 1e-9)).sum())} above the ceiling")
    a.legend(fontsize=7)
    a = ax[1]
    Cs = np.linspace(0, 2048, 200)
    for m, col in (("llama3.1-8b", S1), ("qwen2.5-7b", S2), ("deepseek-v2-lite", S3), ("llama3-70b", S4)):
        model = get_model(m)
        n = chips_for(m, "A")
        W = model.weight_params_read(1) * 2 / n
        a.plot(Cs, 1 / (1 - Cs * MB / W), color=col, lw=2, label=f"{m} (W/chip {W / 1e9:.1f} GB)")
    a.axvline(1024, color=INK2, lw=1, ls=":")
    a.text(1060, 1.6, "largest DSE option\n(+1 GB per chip)", fontsize=7, color=INK2)
    a.set_xlabel("extra pinned SRAM per chip (MB)")
    a.set_ylabel("speedup ceiling (one $\\eta$)")
    a.set_title("Ceiling set by weight bytes per chip only")
    a.legend(fontsize=7)
    save(fig, "fig_laws_sram")

    # L2 parity
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    a = ax[0]
    mem = l2[l2.bind_attn != "cuda"]
    cud = l2[l2.bind_attn == "cuda"]
    a.scatter(mem.engine, mem.closed, s=8, alpha=0.5, color=S1,
              label=f"attention memory-bound ({len(mem):,}; max err {mem.err.abs().max() * 100:.2f}%)")
    a.scatter(cud.engine, cud.closed, s=10, alpha=0.8, color=S2, marker="^",
              label=f"attention CUDA-core-bound ({len(cud)})")
    mx = l2.engine.max() * 1.05
    a.plot([0.5, mx], [0.5, mx], color=INK2, lw=1, ls="--")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("engine speedup (full 4-roof model)")
    a.set_ylabel("closed-form speedup (byte-Amdahl, L2)")
    a.set_title(f"L2: {len(l2):,} rows, median |err| {l2.err.abs().median() * 100:.2f}%")
    a.legend(fontsize=7)
    a = ax[1]
    e = l2.err.abs() * 100
    bins = np.logspace(-4, 2, 40)
    a.hist(np.clip(e, 1e-4, None), bins=bins, color=S1)
    a.set_xscale("log")
    a.set_xlabel("|closed form - engine| / engine (%)")
    a.set_ylabel("rows")
    a.set_title(f"{(e < 1).mean() * 100:.1f}% of rows within 1%")
    save(fig, "fig_laws_amdahl")

    # L3: speedup vs S for 8B with predicted switch
    model, hw, cal = get_model("llama3.1-8b"), get_hw("h100"), CALIBS["global"]
    Ss = np.unique(np.logspace(np.log10(1024), np.log10(131072), 60).astype(int))
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for a, B in zip(ax, (8, 1)):
        base = [evaluate(model, hw, int(S), B, calib=cal)["tokens_per_s"] for S in Ss]
        for k, ls in ((1, "-"), (2, "--")):
            hwk = hw.with_(hbm_stacks=5 + k)
            y = [evaluate(model, hwk, int(S), B, calib=cal)["tokens_per_s"] / b0 for S, b0 in zip(Ss, base)]
            a.plot(Ss, y, color=S2, ls=ls, lw=2, label=f"+{k} stack{'s' if k > 1 else ''} (BF16)")
        for (lab, comp), col in zip([("FP8", SWITCH_COMPS["FP8"]), ("INT4 g64", SWITCH_COMPS["INT4 g64"])], (S3, S1)):
            y = [evaluate(model, hw, int(S), B, comp, calib=cal)["tokens_per_s"] / b0 for S, b0 in zip(Ss, base)]
            a.plot(Ss, y, color=col, lw=2, label=f"{lab} KV, 0 mm$^2$")
            for k in (1, 2):
                sw = switch_context(model, hw, B, comp, k, cal)
                if np.isfinite(sw) and Ss[0] <= sw <= Ss[-1]:
                    a.axvline(sw, color=col, lw=0.8, ls=":" if k == 1 else "-.")
        a.set_xscale("log", base=2)
        a.set_xlabel("context S (tokens)")
        a.set_ylabel("speedup vs BF16 at same B")
        a.set_title(f"fixed batch B = {B}")
        a.plot([], [], color=INK2, lw=0.8, ls=":", label="closed-form $S_{sw}$ vs +1 stack")
        a.plot([], [], color=INK2, lw=0.8, ls="-.", label="closed-form $S_{sw}$ vs +2 stacks")
        a.legend(fontsize=6.5)
    fig.suptitle("LLaMA-3.1-8B on H100 (global calibration): where 0-mm$^2$ compression overtakes extra HBM stacks",
                 fontsize=9.5)
    save(fig, "fig_laws_switch")


def main():
    df = run_sweeps()
    l1 = check_l1(df)
    l2 = check_l2(df)
    l3 = check_l3()
    l1.to_csv(os.path.join(OUT, "laws_l1_sram.csv"), index=False)
    l2.to_csv(os.path.join(OUT, "laws_l2_amdahl.csv"), index=False)
    l3.to_csv(os.path.join(OUT, "laws_l3_switch.csv"), index=False)
    figs(l1, l2, l3)

    viol_cfg = int((l1.speedup_sram > l1.bound_cfg * (1 + 1e-9)).sum())
    viol_ceil = int((l1.speedup_sram > l1.ceiling * (1 + 1e-9)).sum())
    tight = ((l1.speedup_sram - 1) / (l1.bound_cfg - 1)).replace([np.inf, -np.inf], np.nan)
    big = l2[l2.err.abs() > 0.01]
    l3f = l3[np.isfinite(l3.err)]
    s = {
        "n_rows_swept": int(len(df)),
        "L1": {"rows": int(len(l1)), "violations_config_bound": viol_cfg, "violations_ceiling": viol_ceil,
               "max_sram_speedup": float(l1.speedup_sram.max()), "max_ceiling_in_grid": float(l1.ceiling.max()),
               "median_tightness": float(tight.median()), "max_tightness": float(tight.max()),
               "batch_always_unchanged": bool(l1.same_B.all())},
        "L2": {"rows": int(len(l2)), "median_abs_err_pct": float(l2.err.abs().median() * 100),
               "p95_abs_err_pct": float(l2.err.abs().quantile(0.95) * 100),
               "max_abs_err_pct": float(l2.err.abs().max() * 100),
               "frac_within_1pct": float((l2.err.abs() < 0.01).mean()),
               "rows_over_1pct_by_dominant": big.dominant.value_counts().to_dict(),
               "rows_over_1pct_with_attention_not_cuda_bound": int((big.bind_attn != "cuda").sum()),
               "median_abs_err_pct_attention_memory_bound": float(l2[l2.bind_attn != "cuda"].err.abs().median() * 100),
               "max_abs_err_pct_attention_memory_bound": float(l2[l2.bind_attn != "cuda"].err.abs().max() * 100),
               "rows_attention_cuda_bound": int((l2.bind_attn == "cuda").sum()),
               "rows_over_1pct_by_model": big.model.value_counts().to_dict()},
        "L3": {"cases": int(len(l3)), "finite_cases": int(len(l3f)),
               "median_abs_err_pct": float(l3f.err.abs().median() * 100),
               "max_abs_err_pct": float(l3f.err.abs().max() * 100),
               "llama3.1-8b_B8_global": l3[(l3.model == "llama3.1-8b") & (l3.B == 8) & (l3.calib == "global")]
               [["comp", "k", "r", "kappa_c", "S_closed", "S_engine"]].round(3).to_dict("records")},
    }
    json.dump(s, open(os.path.join(OUT, "laws_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    main()
