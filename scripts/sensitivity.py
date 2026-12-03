#!/usr/bin/env python3
"""Assumption-robustness and sensitivity analysis for Project 13.

Perturbs cost parameters and empirical assumptions (+-20% to +-50%) across regimes
to test whether the per-regime hierarchy recommendation is stable or sensitive.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd
from kvroofline import get_hw, get_model
from kvroofline.cost import CostParams
from kvroofline.dse import DEFAULT_REGIMES, Grid, Regime, best_by_family, iso_area_best, sweep
from kvroofline.engine import Calibration
from kvroofline.quality import QualityTable

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:,.3g}")


def describe(r) -> str:
    parts = []
    if r["sram_extra_mb"] > 0:
        kvf = "KV" if r["sram_kv_frac"] >= 1 else ("weights" if r["sram_kv_frac"] <= 0 else f"{r['sram_kv_frac']:.0%} KV")
        parts.append(f"+{int(r['sram_extra_mb'])} MB SRAM (pins {kvf})")
    if r["hbm_extra_stacks"] > 0:
        parts.append(f"+{int(r['hbm_extra_stacks'])} HBM stack")
    if r["hbm_speed"] > 1:
        parts.append(f"HBM x{r['hbm_speed']:.2f} pin speed")
    if r["comp"] != "KV16":
        parts.append(r["comp"])
    return ", ".join(parts) if parts else "baseline"


def run_sensitivity(model_name="llama3.1-8b", hw_name="h100", quality_csv="data/quality_table.csv",
                    out_dir="results/report"):
    import json
    model = get_model(model_name)
    base_hw = get_hw(hw_name)
    have_q = os.path.exists(quality_csv)

    def qt(**kw):
        return (QualityTable.from_csv(quality_csv, model=model.name, max_context=model.max_context or None, **kw)
                if have_q else QualityTable.placeholder())

    split = Calibration(**json.load(open("data/calib_split.json"))) if os.path.exists("data/calib_split.json") else None
    glob = Calibration(**json.load(open("data/calib.json"))) if os.path.exists("data/calib.json") else Calibration()

    # name, kind, CostParams, hw override, theta, rho, dequant, gate, batch cap, quality table kwargs, calibration
    P = [
        ("Baseline (default)", "-", CostParams(), {}, 1.0, 0.0, 6.0, 1.0, None, {}, glob),
        ("SRAM density +30% (5.07 MB/mm2)", "cost", CostParams(sram_mb_per_mm2=5.07), {}, 1.0, 0.0, 6.0, 1.0, None, {}, glob),
        ("SRAM density -30% (2.73 MB/mm2)", "cost", CostParams(sram_mb_per_mm2=2.73), {}, 1.0, 0.0, 6.0, 1.0, None, {}, glob),
        ("SRAM energy +50% (0.15 pJ/bit)", "cost", CostParams(sram_e0_pj_bit=0.15), {}, 1.0, 0.0, 6.0, 1.0, None, {}, glob),
        ("Package area weight 0.25", "cost", CostParams(pkg_area_weight=0.25), {}, 1.0, 0.0, 6.0, 1.0, None, {}, glob),
        ("Package area weight 0.75", "cost", CostParams(pkg_area_weight=0.75), {}, 1.0, 0.0, 6.0, 1.0, None, {}, glob),
        # fixed: the old version changed hbm_speed_energy_exp, which has no effect at pin-speed 1.0
        ("HBM energy -30% (2.73 pJ/bit)", "cost", CostParams(), {"hbm_pj_per_bit": base_hw.hbm_pj_per_bit * 0.7},
         1.0, 0.0, 6.0, 1.0, None, {}, glob),
        ("KV access skew theta=0.5", "behaviour", CostParams(), {}, 0.5, 0.0, 6.0, 1.0, None, {}, glob),
        ("Prefix sharing rho=0.2", "behaviour", CostParams(), {}, 1.0, 0.2, 6.0, 1.0, None, {}, glob),
        ("Dequant 10 FLOP/elem", "behaviour", CostParams(), {}, 1.0, 0.0, 10.0, 1.0, None, {}, glob),
        ("Dequant 3 FLOP/elem", "behaviour", CostParams(), {}, 1.0, 0.0, 3.0, 1.0, None, {}, glob),
        ("Quality gate 0.5%", "driver", CostParams(), {}, 1.0, 0.0, 6.0, 0.5, None, {}, glob),
        ("Quality gate 2.0%", "driver", CostParams(), {}, 1.0, 0.0, 6.0, 2.0, None, {}, glob),
        ("Quality deltas x1.5", "driver", CostParams(), {}, 1.0, 0.0, 6.0, 1.0, None, {"scale": 1.5}, glob),
        ("Strict quality evidence", "driver", CostParams(), {}, 1.0, 0.0, 6.0, 1.0, None, {"strict": True}, glob),
        ("Batch cap 16", "driver", CostParams(), {}, 1.0, 0.0, 6.0, 1.0, 16, {}, glob),
        ("Batch cap 4", "driver", CostParams(), {}, 1.0, 0.0, 6.0, 1.0, 4, {}, glob),
    ]
    if split is not None:
        P.append(("Split calibration (lin/attn)", "driver", CostParams(), {}, 1.0, 0.0, 6.0, 1.0, None, {}, split))

    print("=" * 80)
    print(f"ASSUMPTION ROBUSTNESS & SENSITIVITY ANALYSIS: {model.name} on {hw_name}")
    print("=" * 80)
    rows = []
    for reg in DEFAULT_REGIMES:
        chips = 2 if reg.name == "C_ultra_long" and model.name == "llama3.1-8b" else 1
        print(f"\n--- Regime {reg.name}: S={reg.S:,}, B<={reg.B}, chips={chips} ---")
        for name, kind, cost_p, hwo, theta, rho, deq, gate, cap, qkw, cal in P:
            hw = base_hw.with_(n_chips=chips, **hwo)
            r_ = Regime(reg.name, reg.S, cap or reg.B, reg.note)
            grid = Grid(sram_extra_mb=[0, 128, 512], hbm_extra_stacks=[0, 1, 2], kv_bits=[16, 8, 4],
                        groups=[64, 128], evict=[("none", None), ("quest", 4096), ("quest", 16384)])
            df = sweep(model, hw, r_, grid=grid, qt=qt(**qkw), gate_pct=gate, batch_mode="max",
                       theta=theta, rho=rho, dequant_flops=deq, cost=cost_p, calib=cal)
            df["config"] = df.apply(describe, axis=1)
            iso = iso_area_best(df, budgets=(0, 100, 150))
            pick = {b: iso[iso["area_budget_mm2"] == b].iloc[0] for b in (0, 100, 150)
                    if len(iso[iso["area_budget_mm2"] == b])}
            g = df[df["feasible"] & df["passes_gate"]]
            sram_only = g[g["family"].isin(["SRAM"])]["speedup"].max()
            rows.append({"regime": reg.name, "perturbation": name, "kind": kind,
                         "best_0mm2": pick[0]["config"] if 0 in pick else "-",
                         "speedup_0mm2": float(pick[0]["speedup"]) if 0 in pick else float("nan"),
                         "best_100mm2": pick[100]["config"] if 100 in pick else "-",
                         "speedup_100mm2": float(pick[100]["speedup"]) if 100 in pick else float("nan"),
                         "speedup_150mm2": float(pick[150]["speedup"]) if 150 in pick else float("nan"),
                         "energy_0mm2_mj": float(pick[0]["energy_mj_per_token"]) if 0 in pick else float("nan"),
                         "best_sram_only": float(sram_only) if len(g) else float("nan")})
        sub = pd.DataFrame([r for r in rows if r["regime"] == reg.name])
        print(sub[["perturbation", "best_0mm2", "speedup_0mm2", "best_100mm2", "speedup_100mm2",
                   "best_sram_only"]].to_string(index=False))

    out = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    out.to_csv(os.path.join(out_dir, "sensitivity.csv"), index=False)

    # findings computed from the data (no hard-coded numbers)
    print("\nRobustness findings (computed):")
    for reg in DEFAULT_REGIMES:
        sub = out[out["regime"] == reg.name]
        base = sub[sub["perturbation"] == "Baseline (default)"].iloc[0]
        cost = sub[sub["kind"].isin(["cost", "behaviour"])]
        same0 = (cost["best_0mm2"] == base["best_0mm2"]).mean() * 100
        drv = sub[sub["kind"] == "driver"]
        print(f"  {reg.name}: default 0 mm2 winner '{base['best_0mm2']}' at {base['speedup_0mm2']:.2f}x; unchanged under "
              f"{same0:.0f}% of cost/behaviour perturbations; drivers move the 0 mm2 speedup to "
              f"{drv['speedup_0mm2'].min():.2f}-{drv['speedup_0mm2'].max():.2f}x; SRAM-only never exceeds "
              f"{sub['best_sram_only'].max():.3f}x.")
    print(f"\nWrote {out_dir}/sensitivity.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="llama3.1-8b")
    ap.add_argument("--hw", default="h100")
    ap.add_argument("--quality-csv", default="data/quality_table.csv")
    a = ap.parse_args()
    run_sensitivity(a.model, a.hw, a.quality_csv)


if __name__ == "__main__":
    main()
