#!/usr/bin/env python3
"""Second-platform validation on Apple M5 (unified LPDDR5X memory), from measurements anyone can repeat.

  python scripts/measure_decode_local.py --bench                      # data/raw/bench_m5.json
  python scripts/measure_decode_local.py --model-id ... --key ...     # data/measurements_m5.csv
  python analysis/m5_validation.py
  python analysis/m5_validation.py --tag t4 --hw t4     # any other device measured with --hw/--tag t4

Calibration tiers (TPOT; MAPE reported leave-one-MODEL-out, i.e. the model is predicted with parameters
fitted on the other four models only, plus an every-4th-point hold-out):
  T0  datasheet roofline        : eta = 1 at 153 GB/s, no overhead (0 fitted parameters)
  T1  micro-benchmark roofline  : eta_lin, eta_attn from kernel micro-benchmarks (not from TPOT), per-layer
                                  dispatch overhead fitted (1 parameter)
  T2  global                    : eta, per-layer overhead fitted (2 parameters)
  T3  split                     : eta_lin, eta_attn, per-layer overhead fitted (3 parameters)
Decode-line decomposition: for each (model, B) TPOT is linear in S; the slope gives the bandwidth the attention
kernels actually reach and the intercept the weight-stream bandwidth, measured directly from decode.
Outputs: results/m5/m5_*.csv, m5_summary.json; docs/figures/fig_m5_*.pdf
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
from scipy.optimize import least_squares  # noqa: E402

from kvroofline import evaluate, get_hw, get_model  # noqa: E402
from kvroofline.engine import Calibration  # noqa: E402
from kvroofline.laws import step_terms  # noqa: E402

FIG = os.path.join(ROOT, "docs", "figures")
OUT = os.path.join(ROOT, "results", "m5")
os.makedirs(OUT, exist_ok=True)
S1, S2, S3, S4, S5 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#d6336c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.axisbelow": True,
})
class _Col(dict):
    def __missing__(self, k):
        return ["#2d3436", "#e17055", "#0984e3", "#00cec9", "#fdcb6e"][len(k) % 5]


COL = _Col({"qwen2.5-0.5b": S1, "qwen2.5-1.5b": S2, "qwen2.5-3b": S3, "smollm2-1.7b": S4, "tinyllama-1.1b": S5})
_args = sys.argv[1:]
TAG = _args[_args.index("--tag") + 1] if "--tag" in _args else "m5"           # file tag: measurements_<tag>.csv ...
HW = get_hw(_args[_args.index("--hw") + 1] if "--hw" in _args else TAG)
LABEL = "Apple M5" if TAG == "m5" else HW.name


def save(fig, name):
    # the M5 figures are report figures (PDF in docs/figures); other devices get PNGs next to their CSVs
    if TAG == "m5":
        fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    else:
        fig.savefig(os.path.join(OUT, f"{name}.png"))
    plt.close(fig)


def pred(df, cal):
    """cal: a Calibration, or a callable model_key -> Calibration (per-model attention efficiency)."""
    f = cal if callable(cal) else (lambda m: cal)
    return np.array([evaluate(get_model(r.model), HW, int(r.S), int(r.B), calib=f(r.model))["tpot_ms"]
                     for r in df.itertuples()])


def mape(p, m):
    return float(np.mean(np.abs(p - m) / m) * 100)


SHAPES = {}
p_sh = os.path.join(ROOT, "data", "raw", f"bench_{TAG}_shapes.json")
if os.path.exists(p_sh):
    SHAPES = {k: v["GBps"] * 1e9 / HW.hbm_bw for k, v in json.load(open(p_sh)).items()}

TIERS = {
    # T1s: eta_lin from GEMV micro-benchmarks, eta_attn from a micro-benchmark of the model's OWN attention
    # shape (H_kv, g, d); only the per-layer dispatch overhead is fitted
    "T1s": (lambda x, mb: (lambda m: Calibration(bw_eff=mb[0], bw_eff_attn=SHAPES[m], t_layer_us=x[0])),
            [20.0], [0.0], [5000.0]),
    "T1": (lambda x, mb: Calibration(bw_eff=mb[0], bw_eff_attn=mb[1], t_layer_us=x[0]), [20.0], [0.0], [5000.0]),
    "T2": (lambda x, mb: Calibration(bw_eff=x[0], t_layer_us=x[1]), [0.7, 20.0], [0.05, 0.0], [1.0, 5000.0]),
    "T3": (lambda x, mb: Calibration(bw_eff=x[0], bw_eff_attn=x[1], t_layer_us=x[2]), [0.7, 0.5, 20.0],
           [0.05, 0.05, 0.0], [1.0, 1.0, 5000.0]),
}


def fit(tier, df, mb):
    mk, x0, lo, hi = TIERS[tier]
    meas = df.tpot_ms.to_numpy(float)
    res = least_squares(lambda x: np.log(pred(df, mk(x, mb))) - np.log(meas), x0, bounds=(lo, hi))
    return mk(res.x, mb)


def decode_lines(df):
    """TPOT = a + b*S per (model, B): measured weight-stream and attention bandwidth."""
    rows = []
    for (m, B), g in df.groupby(["model", "B"]):
        if len(g) < 3:
            continue
        b, a = np.polyfit(g.S, g.tpot_ms, 1)
        r2 = 1 - np.sum((g.tpot_ms - (a + b * g.S)) ** 2) / np.sum((g.tpot_ms - g.tpot_ms.mean()) ** 2)
        model = get_model(m)
        kv_tok = model.n_layers * model.kv_elems_per_token_layer() * 2.0          # bytes per token (BF16)
        w = model.weight_params_read(B) * 2.0
        rows.append(dict(model=m, B=B, g=model.g, head_dim=model.head_dim, n_kv_heads=model.n_kv_heads,
                         intercept_ms=a, slope_ms_per_ktok=b * 1e3, r2=r2,
                         attn_GBps=B * kv_tok / (b * 1e-3) / 1e9, eta_attn_meas=B * kv_tok / (b * 1e-3) / HW.hbm_bw,
                         weights_GB=w / 1e9, weight_time_lower_ms=w / HW.hbm_bw * 1e3))
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", f"measurements_{TAG}.csv"))
    bench = json.load(open(os.path.join(ROOT, "data", "raw", f"bench_{TAG}.json")))
    gemv = np.median([bench["gemv_8k_GBps"], bench["gemv_mlp_GBps"]])
    attn = np.median([v for k, v in bench.items() if k.startswith("attn_")])
    mb = (gemv * 1e9 / HW.hbm_bw, attn * 1e9 / HW.hbm_bw)
    models = sorted(df.model.unique())
    df["holdout"] = np.arange(len(df)) % 4 == 3

    out = {"n_points": int(len(df)), "models": models, "bench_eta_lin": mb[0], "bench_eta_attn": mb[1],
           "bench": {k: v for k, v in bench.items() if k != "linear_layout"}, "tiers": {}}
    ideal = pred(df, Calibration())
    out["tiers"]["T0"] = {"mape_all": mape(ideal, df.tpot_ms.values), "params": 0}
    df["pred_T0"] = ideal
    for tier in (["T1s"] if SHAPES else []) + ["T1", "T2", "T3"]:
        # leave-one-model-out
        lomo = np.zeros(len(df))
        per_model = {}
        for m in models:
            tr, te = df[df.model != m], df.model == m
            cal = fit(tier, tr, mb)
            lomo[te.values] = pred(df[te], cal)
            per_model[m] = mape(lomo[te.values], df.tpot_ms[te].values)
        df[f"pred_{tier}_lomo"] = lomo
        cal_all = fit(tier, df[~df.holdout], mb)
        ho = df.holdout.values
        p_all = pred(df, cal_all)
        out["tiers"][tier] = {
            "params": len(TIERS[tier][1]),
            "fit_on_train": ({k: v for k, v in cal_all.__dict__.items() if v not in (None, 0.0, 1.0)}
                             if not callable(cal_all) else {"t_layer_us": cal_all("qwen2.5-1.5b").t_layer_us,
                                                            "eta_attn_by_model": SHAPES}),
            "mape_heldout_points": mape(p_all[ho], df.tpot_ms[ho].values),
            "mape_leave_one_model_out": mape(lomo, df.tpot_ms.values),
            "lomo_per_model": per_model,
        }
    df.to_csv(os.path.join(OUT, f"{TAG}_predictions.csv"), index=False)

    lines = decode_lines(df)
    lines.to_csv(os.path.join(OUT, f"{TAG}_decode_lines.csv"), index=False)
    out["decode_lines"] = {
        "median_r2": float(lines.r2.median()), "min_r2": float(lines.r2.min()),
        "eta_attn_by_model_B8": lines[lines.B == 8].set_index("model").eta_attn_meas.round(3).to_dict(),
        "eta_attn_by_model_B1": lines[lines.B == 1].set_index("model").eta_attn_meas.round(3).to_dict(),
    }

    # S* (time-domain) measured vs predicted, with the a-priori per-shape calibration (T1s) if available
    cal3 = fit("T3", df, mb)
    calS = fit("T1s", df, mb) if SHAPES else (lambda m: cal3)
    rows = []
    for r in lines.itertuples():
        model = get_model(r.model)
        c = calS(r.model)
        st = step_terms(model, HW, 16384, int(r.B), calib=c)
        s_pred = (st.T_w * 1e3) / (r.B * st.tau_seq * 1e3 / 16384)
        t_fix = (c.t_fixed_us + model.n_layers * c.t_layer_us) * 1e-3
        s_meas = (r.intercept_ms - t_fix) / (r.slope_ms_per_ktok / 1e3)
        rows.append(dict(model=r.model, B=r.B, S_star_pred=s_pred, S_star_meas=s_meas,
                         err=(s_pred - s_meas) / s_meas))
    ss = pd.DataFrame(rows)
    ss.to_csv(os.path.join(OUT, f"{TAG}_sstar.csv"), index=False)
    out["s_star"] = {"median_abs_err_pct": float(ss.err.abs().median() * 100),
                     "max_abs_err_pct": float(ss.err.abs().max() * 100)}

    # HF-style 3-D layout pathology
    p3 = os.path.join(ROOT, "data", f"measurements_{TAG}_layout3d.csv")
    if os.path.exists(p3):
        d3 = pd.read_csv(p3)
        d3["pred"] = pred(d3, cal3)
        d3["ratio"] = d3.tpot_ms / d3.pred
        two = df.set_index(["model", "S", "B"]).tpot_ms
        d3["tpot_2d"] = [two.get((r.model, r.S, r.B), np.nan) for r in d3.itertuples()]
        d3.to_csv(os.path.join(OUT, f"{TAG}_layout3d.csv"), index=False)
        out["layout3d"] = d3.groupby("B").ratio.median().round(2).to_dict()
        out["layout3d_slowdown_vs_2d"] = (d3.tpot_ms / d3.tpot_2d).groupby(d3.B).median().round(2).to_dict()
        out["linear_layout_bench"] = bench.get("linear_layout")
    else:
        d3 = None

    # Quest decode kernels: out-of-sample (calibration fitted on dense decode only)
    pq = os.path.join(ROOT, "data", f"measurements_{TAG}_quest.csv")
    dq = None
    if os.path.exists(pq):
        from kvroofline import Compression
        dq = pd.read_csv(pq)
        dq["evict_budget"] = dq.evict_budget.fillna(0).astype(int)
        cal = calS if SHAPES else (lambda m: cal3)
        pr = []
        for r in dq.itertuples():
            comp = Compression(evict_policy="quest", evict_budget=int(r.evict_budget)) if r.evict_budget else Compression()
            pr.append(evaluate(get_model(r.model), HW, int(r.S), int(r.B), comp, calib=cal(r.model))["tpot_ms"])
        dq["pred"] = pr
        # gather-aware accounting: this kernel copies the selected pages (read, write a contiguous copy, read it
        # again), i.e. 2 extra passes over the selected KV that a fused Quest kernel would not make
        extra = []
        for r in dq.itertuples():
            m, c = get_model(r.model), cal(r.model)
            extra.append(2 * r.B * m.n_layers * m.kv_elems_per_token_layer() * 2 * r.evict_budget
                         / (HW.hbm_bw * c.attn_bw_eff) * 1e3)
        dq["pred_gather"] = dq.pred + np.array(extra)
        dense = dq[dq.evict_budget == 0].set_index(["model", "S", "B"])
        dq["speedup_meas"] = [dense.tpot_ms.get((r.model, r.S, r.B), np.nan) / r.tpot_ms for r in dq.itertuples()]
        dq["speedup_pred"] = [dense.pred.get((r.model, r.S, r.B), np.nan) / r.pred for r in dq.itertuples()]
        dq.to_csv(os.path.join(OUT, f"{TAG}_quest.csv"), index=False)
        q = dq[dq.evict_budget > 0]
        out["quest"] = {
            "points": int(len(q)),
            "tpot_mape_pct": mape(q.pred.values, q.tpot_ms.values),
            "dense_tpot_mape_pct": mape(dq[dq.evict_budget == 0].pred.values, dq[dq.evict_budget == 0].tpot_ms.values),
            "speedup_mape_pct": mape(q.speedup_pred.values, q.speedup_meas.values),
            "tpot_mape_gather_aware_pct": mape(q.pred_gather.values, q.tpot_ms.values),
            "bias_plain_pct": float(((q.pred - q.tpot_ms) / q.tpot_ms).mean() * 100),
            "bias_gather_aware_pct": float(((q.pred_gather - q.tpot_ms) / q.tpot_ms).mean() * 100),
            "max_speedup_meas": float(q.speedup_meas.max()),
            "by_budget": q.groupby("evict_budget").apply(lambda g: dict(
                tpot_mape=mape(g.pred.values, g.tpot_ms.values),
                tpot_mape_gather_aware=mape(g.pred_gather.values, g.tpot_ms.values),
                speedup_mape=mape(g.speedup_pred.values, g.speedup_meas.values))).to_dict(),
        }

    json.dump(out, open(os.path.join(OUT, f"{TAG}_summary.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    figures(df, lines, d3, cal3)
    if dq is not None:
        fig, a = plt.subplots(figsize=(5.4, 3.6))
        q = dq[dq.evict_budget > 0]
        for (m, bud), g in q.groupby(["model", "evict_budget"]):
            a.scatter(g.speedup_meas, g.speedup_pred, s=28, color=COL[m], marker="o" if bud == 1024 else "s",
                      label=f"{m}, Quest-{bud // 1024}k")
        lim = [0.4, max(q.speedup_meas.max(), q.speedup_pred.max()) * 1.1]
        a.plot(lim, lim, color=INK2, lw=1, ls="--")
        a.axhline(1, color=GRID, lw=1)
        a.axvline(1, color=GRID, lw=1)
        a.set_xlabel("measured speedup over dense decode")
        a.set_ylabel("roofline-predicted speedup")
        a.set_title(f"Quest decode kernels on {LABEL} (out-of-sample): speedup MAPE {out['quest']['speedup_mape_pct']:.1f}%",
                    fontsize=8.5)
        a.legend(fontsize=6.5)
        save(fig, f"fig_{TAG}_quest")


def figures(df, lines, d3, cal3):
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=False)
    for a, B in zip(ax, (1, 8)):
        for m, g in df[df.B == B].groupby("model"):
            g = g.sort_values("S")
            a.plot(g.S, g.tpot_ms, "o", color=COL[m], ms=5)
            a.plot(g.S, g["pred_T1s_lomo" if "pred_T1s_lomo" in g else "pred_T3_lomo"], "-", color=COL[m], lw=1.8,
                   label=m)
        a.set_xscale("log", base=2)
        a.set_xlabel("context S (tokens)")
        a.set_ylabel("TPOT (ms)")
        a.set_title(f"B = {B}")
        a.legend(fontsize=7)
    fig.suptitle(f"{LABEL} decode: measured (dots) vs leave-one-model-out roofline prediction (lines, tier T1s)",
                 fontsize=9.5)
    save(fig, f"fig_{TAG}_tpot")

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
    a = ax[0]
    tiers = [("pred_T0", INK2, "T0 datasheet, 0 fit"), ("pred_T3_lomo", S2, "T3 split, 3 fit (LOMO)")]
    if "pred_T1s_lomo" in df:
        tiers.append(("pred_T1s_lomo", S1, "T1s per-shape micro-bench, 1 fit (LOMO)"))
    for t, col, lab in tiers:
        a.scatter(df.tpot_ms, df[t], s=10, color=col, alpha=0.7, label=f"{lab}: {mape(df[t].values, df.tpot_ms.values):.1f}%")
    lim = [df.tpot_ms.min() * 0.6, df.tpot_ms.max() * 1.3]
    a.plot(lim, lim, color=INK2, lw=1, ls="--")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("measured TPOT (ms)")
    a.set_ylabel("predicted TPOT (ms)")
    a.set_title("TPOT parity (MAPE in legend)")
    a.legend(fontsize=7)
    a = ax[1]
    agg = lines.groupby("model").agg(eta=("eta_attn_meas", "mean"), lo=("eta_attn_meas", "min"),
                                     hi=("eta_attn_meas", "max")).reset_index()
    agg["bench"] = agg.model.map(SHAPES)
    agg = agg.sort_values("eta")
    y = np.arange(len(agg))
    a.barh(y + 0.2, agg.eta * 100, height=0.38, color=[COL[m] for m in agg.model],
           xerr=[(agg.eta - agg.lo) * 100, (agg.hi - agg.eta) * 100], error_kw=dict(lw=1, ecolor=INK2),
           label="from decode slope dTPOT/dS (all B)")
    if agg.bench.notna().all():
        a.barh(y - 0.2, agg.bench * 100, height=0.38, color="white", edgecolor=[COL[m] for m in agg.model],
               hatch="////", label="attention micro-benchmark at the model's shape")
    labs = [f"{m}\n$g$={get_model(m).g}, $d$={get_model(m).head_dim}" for m in agg.model]
    a.set_yticks(y)
    a.set_yticklabels(labs, fontsize=7)
    a.axvline(cal3.bw_eff * 100, color=INK, lw=1, ls="--")
    a.text(cal3.bw_eff * 100 - 1, len(agg) - 0.45, "weight stream", fontsize=7, ha="right")
    a.set_xlim(0, 100)
    a.set_xlabel(f"attention bandwidth (% of {HW.hbm_bw / 1e9:.0f} GB/s)")
    a.set_title("Attention efficiency depends on kernel shape")
    a.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save(fig, f"fig_{TAG}_decomp")

    if d3 is not None:
        fig, a = plt.subplots(figsize=(5.2, 3.4))
        for S, col in zip(sorted(d3.S.unique()), (S1, S2, S3)):
            g = d3[d3.S == S].sort_values("B")
            a.plot(g.B, g.ratio, "o-", color=col, lw=2, label=f"[B,1,H] layout, S = {S:,}")
            g2 = df[(df.model == "qwen2.5-1.5b") & (df.S == S)].sort_values("B")
            if len(g2):
                a.plot(g2.B, g2.tpot_ms / pred(g2, cal3), "s--", color=col, lw=1, alpha=0.7,
                       label=f"[B,H] layout, S = {S:,}")
        a.plot([1, 8], [1, 8], color=INK2, lw=0.8, ls=":", label="weights re-read once per sequence (ratio = B)")
        a.set_xscale("log", base=2)
        a.set_yscale("log", base=2)
        a.set_xlabel("batch B")
        a.set_ylabel("measured / roofline-predicted TPOT")
        a.set_title("Qwen2.5-1.5B on MPS: the roofline flags per-sequence weight re-reads")
        a.legend(fontsize=6.5)
        save(fig, f"fig_{TAG}_layout")


if __name__ == "__main__":
    main()
