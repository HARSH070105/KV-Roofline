#!/usr/bin/env python3
"""Final-report analysis: validation audit, robustness checks and report figures.

Everything in the report that is not produced by run_dse.py / validate.py / the other analysis scripts is
produced here (needs the sweeps in results/sweeps/ and results/report/sensitivity.csv):

  python analysis/report_analysis.py

Outputs
  docs/figures/fig_val_hbm.png            predicted vs measured HBM bytes/step
  docs/figures/fig_val_tpot.png           TPOT parity (ideal, global calib, split calib) + residual vs S
  docs/figures/fig_comp_validation.png    measured vs predicted fixed-batch KV-compression speedup
  docs/figures/fig_family_speedup.png     best gated speedup per knob family, three regimes (8B, H100)
  docs/figures/fig_iso_area.png           iso-area frontier per regime
  docs/figures/fig_cross_model.png        headline intervention speedup across models
  docs/figures/fig_batch_cap.png          Regime-B speedup vs the batch cap
  docs/figures/fig_crossover.png          KV share of HBM traffic vs context (S*)
  results/report/report_*.csv, report_numbers.json
  (figures are written as PDF)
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
import matplotlib.figure  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kvroofline import Compression, evaluate, get_hw, get_model  # noqa: E402
from kvroofline.engine import Calibration, max_batch  # noqa: E402

FIG = os.path.join(ROOT, "docs", "figures")
OUT = os.path.join(ROOT, "results", "report")
SWEEPS = os.path.join(ROOT, "results", "sweeps")
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

# ---- style: reference palette (categorical slots 1-3), recessive grey axes ---------------------
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 10,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "text.color": INK, "axes.axisbelow": True,
})

_orig_savefig = matplotlib.figure.Figure.savefig


def _savefig_png_pdf(self, fname, *a, **k):     # report figures are vector PDF (used by the LaTeX report)
    if str(fname).endswith(".png"):
        fname = str(fname)[:-4] + ".pdf"
    _orig_savefig(self, fname, *a, **k)


matplotlib.figure.Figure.savefig = _savefig_png_pdf
NUM: dict = {}
CALIB = Calibration(**json.load(open(os.path.join(ROOT, "data", "calib.json"))))


def comp_of(bits, group):
    return Compression(kv_bits=int(bits), group=int(group)) if bits < 16 else Compression()


def mape(p, m):
    return float(np.mean(np.abs(p - m) / m) * 100)


# =================================================================================================
# 1. HBM-byte validation
# =================================================================================================
h = pd.read_csv(os.path.join(ROOT, "data", "hbm_bytes.csv"))
h["pred_gb"] = [evaluate(get_model(r.model), get_hw(r.hw), int(r.S), int(r.B))["hbm_gb_per_step_chip"]
                for r in h.itertuples()]
h["err_pct"] = 100 * (h.pred_gb - h.hbm_gb_per_step) / h.hbm_gb_per_step
h["abs_gap_gb"] = h.hbm_gb_per_step - h.pred_gb
NUM["hbm_mape"] = float(h.err_pct.abs().mean())
NUM["hbm_mean_signed_err"] = float(h.err_pct.mean())
NUM["hbm_n_underpredicted"] = int((h.err_pct < 0).sum())
NUM["hbm_n"] = len(h)
gap = (h.hbm_gb_per_step - h.pred_gb).to_numpy(float)
h["loo_overhead_gb"] = [np.median(np.delete(gap, i)) for i in range(len(gap))]
h["err_corr_pct"] = 100 * (h.pred_gb + h.loo_overhead_gb - h.hbm_gb_per_step) / h.hbm_gb_per_step
NUM["hbm_overhead_gb"] = float(np.median(gap))
NUM["hbm_mape_corrected_loo"] = float(h.err_corr_pct.abs().mean())
NUM["hbm_mean_signed_corrected_loo"] = float(h.err_corr_pct.mean())
h.to_csv(os.path.join(OUT, "report_hbm_validation.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for (m, g), c in zip(h.groupby("model"), [S1, S2, S3]):
    ax[0].scatter(g.hbm_gb_per_step, g.pred_gb, s=36, color=c, edgecolor="white", lw=1, label=m, zorder=3)
    ax[1].plot(g.S, g.err_pct, "o-", color=c, lw=1.5, ms=5, label=m) if g.B.nunique() == 1 else \
        ax[1].scatter(g.S, g.err_pct, s=36, color=c, edgecolor="white", lw=1, label=m, zorder=3)
lim = [10, 55]
ax[0].plot(lim, lim, color=INK2, lw=1, ls="--")
ax[0].set(xlim=lim, ylim=lim, xlabel="Measured HBM GB / step (Nsight Compute)", ylabel="Predicted GB / step",
          title=f"HBM traffic parity  (MAPE {NUM['hbm_mape']:.1f} %)")
ax[0].legend(loc="upper left")
ax[1].scatter(h.S * 1.05, h.err_corr_pct, s=22, marker="D", facecolor="white", edgecolor=INK, lw=1, zorder=4,
              label=f"+{NUM['hbm_overhead_gb']:.2f} GB/step (LOO): MAPE {NUM['hbm_mape_corrected_loo']:.1f} %")
ax[1].axhline(0, color=INK2, lw=1)
ax[1].set_xscale("log", base=2)
ax[1].legend(fontsize=7, loc="lower right")
ax[1].set(xlabel="Context S (tokens)", ylabel="Prediction error (%)",
          title=f"Signed error: {NUM['hbm_n_underpredicted']}/{NUM['hbm_n']} points under-predicted")
fig.savefig(os.path.join(FIG, "fig_val_hbm.png"))
plt.close(fig)

# =================================================================================================
# 2. TPOT validation: ideal, global calibration (data/calib.json), split linear/attention calibration
# =================================================================================================
m = pd.read_csv(os.path.join(ROOT, "data", "measurements.csv"))
mask = (np.arange(len(m)) % 4) == 3          # identical hold-out to validate.py --holdout 4
ideal = [evaluate(get_model(r.model), get_hw(r.hw, n_chips=int(r.n_chips)), int(r.S), int(r.B),
                  comp_of(r.kv_bits, r.group)) for r in m.itertuples()]
m["t_lin_ideal"] = [e["t_lin_ms"] for e in ideal]
m["t_attn_ideal"] = [e["t_attn_ms"] + e["t_comm_ms"] for e in ideal]
m["pred_ideal"] = [e["tpot_ms"] for e in ideal]
m["pred_global"] = [evaluate(get_model(r.model), get_hw(r.hw, n_chips=int(r.n_chips)), int(r.S), int(r.B),
                             comp_of(r.kv_bits, r.group), calib=CALIB)["tpot_ms"] for r in m.itertuples()]
m["kv_frac_time"] = m.t_attn_ideal / (m.t_lin_ideal + m.t_attn_ideal)


SPLIT = Calibration(**json.load(open(os.path.join(ROOT, "data", "calib_split.json"))))  # validate.py --fit-split
eff_lin, eff_attn = SPLIT.bw_eff, SPLIT.attn_bw_eff
m["pred_split"] = [evaluate(get_model(r.model), get_hw(r.hw, n_chips=int(r.n_chips)), int(r.S), int(r.B),
                            comp_of(r.kv_bits, r.group), calib=SPLIT)["tpot_ms"] for r in m.itertuples()]
for k in ("ideal", "global", "split"):
    m[f"err_{k}"] = 100 * (m[f"pred_{k}"] - m.tpot_ms) / m.tpot_ms
    NUM[f"tpot_mape_{k}_all"] = mape(m[f"pred_{k}"], m.tpot_ms)
    NUM[f"tpot_mape_{k}_heldout"] = mape(m[f"pred_{k}"][mask], m.tpot_ms[mask])
NUM["split_eff_lin"], NUM["split_eff_attn"] = eff_lin, eff_attn
NUM["achieved_bw_tbs_min"] = float((m.hbm_gb_per_step / m.tpot_ms).min())
NUM["achieved_bw_tbs_max"] = float((m.hbm_gb_per_step / m.tpot_ms).max())
r_g = np.corrcoef(np.log2(m.S), m.err_global)[0, 1]
NUM["global_resid_corr_logS"] = float(r_g)
NUM["global_err_S_le_8k"] = float(m.err_global[m.S <= 8192].mean())
NUM["global_err_S_131k"] = float(m.err_global[m.S == 131072].mean())
NUM["split_err_S_le_8k"] = float(m.err_split[m.S <= 8192].mean())
NUM["split_err_S_131k"] = float(m.err_split[m.S == 131072].mean())

# energy column audit: implied board power
m["implied_w_if_mJ"] = m.energy_mj_per_token * 1e-3 * m.B / (m.tpot_ms * 1e-3)
m["implied_w_if_J"] = m.energy_mj_per_token * m.B / (m.tpot_ms * 1e-3)
NUM["energy_implied_w_if_mJ_range"] = [float(m.implied_w_if_mJ.min()), float(m.implied_w_if_mJ.max())]
single = m[m.n_chips == 1]
NUM["energy_implied_w_if_J_range_1chip"] = [float(single.implied_w_if_J.min()), float(single.implied_w_if_J.max())]
model_e = [evaluate(get_model(r.model), get_hw(r.hw, n_chips=int(r.n_chips)), int(r.S), int(r.B),
                    comp_of(r.kv_bits, r.group), calib=CALIB)["energy_mj_per_token"] for r in m.itertuples()]
m["model_energy_mj"] = model_e
NUM["model_energy_mj_range"] = [float(min(model_e)), float(max(model_e))]
m.to_csv(os.path.join(OUT, "report_tpot_validation.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for k, c, lab in (("ideal", S4, "Ideal roofline"), ("global", S1, "Global bw_eff (calib.json)"),
                  ("split", S2, "Split bw_eff (linear / attention)")):
    ax[0].scatter(m.tpot_ms, m[f"pred_{k}"], s=30, color=c, edgecolor="white", lw=1, zorder=3,
                  label=f"{lab}: held-out {NUM[f'tpot_mape_{k}_heldout']:.1f} %")
lim = [3, 35]
ax[0].plot(lim, lim, color=INK2, lw=1, ls="--")
ax[0].set(xlim=lim, ylim=lim, xlabel="Measured TPOT (ms)", ylabel="Predicted TPOT (ms)", title="TPOT parity (29 points, H100)")
ax[0].legend(loc="lower right", fontsize=7)
for k, c, lab in (("global", S1, "Global bw_eff"), ("split", S2, "Split bw_eff")):
    ax[1].scatter(m.S * (1.04 if k == "split" else 0.96), m[f"err_{k}"], s=30, color=c, edgecolor="white",
                  lw=1, zorder=3, label=lab)
ax[1].axhline(0, color=INK2, lw=1)
ax[1].axhspan(-15, 15, color="#f2f2f2", zorder=0)
ax[1].text(4200, 13, "±15 % target", color=INK2, fontsize=7.5, va="top")
ax[1].set_xscale("log", base=2)
ax[1].set(xlabel="Context S (tokens)", ylabel="Error (%)", title="Residual vs context: global calibration drifts with S")
ax[1].legend(loc="lower left")
fig.savefig(os.path.join(FIG, "fig_val_tpot.png"))
plt.close(fig)

# =================================================================================================
# 3. Measured vs predicted fixed-batch compression speedup (same S, B)
# =================================================================================================
rows = []
base = m[m.kv_bits == 16].set_index(["model", "S", "B"])
for r in m[m.kv_bits < 16].itertuples():
    key = (r.model, r.S, r.B)
    if key not in base.index:
        continue
    b = base.loc[key]
    rows.append({"model": r.model, "S": r.S, "B": r.B, "kv": f"KV{r.kv_bits}" + (f"g{r.group}" if r.group else ""),
                 "meas_speedup": b.tpot_ms / r.tpot_ms,
                 "pred_ideal": b.pred_ideal / r.pred_ideal, "pred_global": b.pred_global / r.pred_global,
                 "pred_split": b.pred_split / r.pred_split})
cv = pd.DataFrame(rows)
for k in ("ideal", "global", "split"):
    NUM[f"comp_speedup_mape_{k}"] = mape(cv[f"pred_{k}"], cv.meas_speedup)
cv.to_csv(os.path.join(OUT, "report_compression_validation.csv"), index=False)

fig, ax = plt.subplots(figsize=(6.2, 3.4))
lab = [f"{r.kv}\nS={r.S // 1024}k B={r.B}" for r in cv.itertuples()]
x = np.arange(len(cv))
w = 0.26
ax.bar(x - w, cv.meas_speedup, w * 0.92, color=INK2, label="Measured (vLLM)")
ax.bar(x, cv.pred_global, w * 0.92, color=S1, label="Model, global bw_eff")
ax.bar(x + w, cv.pred_split, w * 0.92, color=S2, label="Model, split bw_eff")
ax.set_xticks(x, lab, fontsize=7)
ax.axhline(1, color=INK2, lw=1)
ax.set(ylabel="Fixed-batch speedup vs BF16",
       title=f"KV-quantisation speedup at fixed (S, B): MAPE {NUM['comp_speedup_mape_global']:.1f} % (global) / "
             f"{NUM['comp_speedup_mape_split']:.1f} % (split)")
ax.title.set_fontsize(8.5)
ax.legend(fontsize=7.5, loc="upper left")
fig.savefig(os.path.join(FIG, "fig_comp_validation.png"))
plt.close(fig)

# =================================================================================================
# 4. DSE: best gated config per family, iso-area, cross-model, split-calibration robustness
# =================================================================================================
FAM_ORDER = ["SRAM", "HBM", "COMP", "SRAM+HBM", "SRAM+COMP", "HBM+COMP", "SRAM+HBM+COMP"]
REG = [("A_short_medium", "A: S = 8k"), ("B_long", "B: S = 128k"), ("C_ultra_long", "C: S = 512k (2 GPUs)")]


def load(model, reg):
    return pd.read_csv(os.path.join(SWEEPS, f"{model}_h100", f"{reg}_sweep.csv"))


def rescale(df, el, ea, ref=CALIB.bw_eff):
    """Re-time sweep rows under split efficiencies (HBM-bound groups only)."""
    tl = np.where(df.bind_lin == "hbm", df.t_lin_ms * ref / el, df.t_lin_ms)
    ta = np.where(df.bind_attn == "hbm", df.t_attn_ms * ref / ea, df.t_attn_ms)
    return df.B / (tl + ta + df.t_comm_ms)


fam_rows, iso_rows, robust = [], [], []
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, (reg, title) in zip(axes, REG):
    d = load("llama3.1-8b", reg)
    g = d[d.feasible & d.passes_gate]
    best = g.loc[g.groupby("family").tokens_per_s.idxmax()].set_index("family")
    fams = [f for f in FAM_ORDER if f in best.index]
    vals = [best.loc[f, "speedup"] for f in fams]
    area = [best.loc[f, "area_added_mm2"] for f in fams]
    colors = [S1 if "COMP" in f else (S2 if f in ("HBM", "SRAM+HBM") else INK2) for f in fams]
    if "SRAM" in fams:
        colors[fams.index("SRAM")] = INK2
    ax.barh(fams, vals, color=colors, height=0.62)
    for i, (v, a_) in enumerate(zip(vals, area)):
        ax.text(v, i, f" {v:.2f}× · {a_:.0f} mm²", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, max(vals) * 1.7)
    ax.axvline(1, color=INK2, lw=1)
    ax.set(title=title, xlabel="Throughput speedup vs BF16 baseline")
    ax.grid(axis="y", visible=False)
    for f in fams:
        fam_rows.append({"regime": reg, "family": f, "config": best.loc[f, "config"], "B": int(best.loc[f, "B"]),
                         "speedup": best.loc[f, "speedup"], "area_mm2": best.loc[f, "area_added_mm2"],
                         "energy_mj_tok": best.loc[f, "energy_mj_per_token"],
                         "energy_delta_pct": 100 * best.loc[f, "d_energy_mj"] / best.loc[f, "base_energy_mj_per_token"],
                         "tpot_ms": best.loc[f, "tpot_ms"], "quality_pct": best.loc[f, "quality_delta_pct"],
                         "quality_measured": bool(best.loc[f, "quality_measured"]),
                         "bound": best.loc[f, "dominant"]})
    # iso-area (measured-quality only vs all)
    for budget in (0, 69, 138, 263, 401):
        sub = g[g.area_added_mm2 <= budget + 1e-6]
        subm = sub[sub.quality_measured]
        iso_rows.append({"regime": reg, "budget_mm2": budget, "best_speedup": sub.speedup.max(),
                         "best_config": sub.loc[sub.tokens_per_s.idxmax(), "config"],
                         "best_speedup_measured_q": subm.speedup.max() if len(subm) else np.nan,
                         "best_config_measured_q": subm.loc[subm.tokens_per_s.idxmax(), "config"] if len(subm) else ""})
    # split-calibration robustness: the same sweep run with data/calib_split.json (results/sweeps/robustness/)
    ds = pd.read_csv(os.path.join(SWEEPS, "robustness", "llama3.1-8b_h100_splitcalib", f"{reg}_sweep.csv"))
    gs = ds[ds.feasible & ds.passes_gate]
    gg = g[g.area_added_mm2 <= 1e-6]
    win = gg.loc[gg.tokens_per_s.idxmax()]
    w0 = gs[gs.area_added_mm2 <= 1e-6].sort_values("tokens_per_s").iloc[-1]
    w138 = gs[gs.area_added_mm2 <= 138 + 1e-6].sort_values("tokens_per_s").iloc[-1]
    robust.append({"regime": reg, "winner_0mm2": win.config, "speedup_global": win.speedup,
                   "winner_0mm2_split": w0.config, "speedup_split": float(w0.speedup),
                   "winner_138mm2_split": w138.config, "speedup_138_split": float(w138.speedup)})
fig.suptitle("LLaMA-3.1-8B on H100: best quality-gated (≤1 % ΔPPL) configuration per knob family", fontsize=10)
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(FIG, "fig_family_speedup.png"))
plt.close(fig)
fam = pd.DataFrame(fam_rows)
fam.to_csv(os.path.join(OUT, "report_family_best.csv"), index=False)
iso = pd.DataFrame(iso_rows)
iso.to_csv(os.path.join(OUT, "report_iso_area.csv"), index=False)
rob = pd.DataFrame(robust)
rob.to_csv(os.path.join(OUT, "report_split_calib_robustness.csv"), index=False)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
for ax, (reg, title) in zip(axes, REG):
    d = load("llama3.1-8b", reg)
    g = d[d.feasible & d.passes_gate]
    for fset, c, lab in ((["SRAM", "HBM", "SRAM+HBM", "baseline"], S2, "Hardware only"),
                         (["COMP", "baseline"], S3, "Compression only"),
                         (None, S1, "Co-design (any)")):
        sub = g if fset is None else g[g.family.isin(fset)]
        xs = np.linspace(0, 401, 200)
        ys = [sub[sub.area_added_mm2 <= x + 1e-6].speedup.max() for x in xs]
        ax.plot(xs, ys, color=c, lw=2, label=lab, drawstyle="steps-post")
    ax.set(title=title, xlabel="Added area budget (mm²)")
axes[0].set_ylabel("Best gated speedup")
axes[0].legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_iso_area.png"))
plt.close(fig)

# cross-model headline
cm = []
for model in ("llama3.1-8b", "qwen2.5-7b", "deepseek-v2-lite", "llama3-70b"):
    for reg, _ in REG:
        d = load(model, reg)
        g = d[d.feasible & d.passes_gate]
        b = d[d.family == "baseline"].iloc[0]
        row = {"model": model, "regime": reg, "base_B": int(b.B), "base_tok_s": b.tokens_per_s,
               "base_bound": b.dominant, "kv_share": b.kv_share_of_hbm, "s_star": b.s_star}
        for lab, fams_ in (("sram", ["SRAM"]), ("hbm", ["HBM"]), ("comp", ["COMP"])):
            sub = g[g.family.isin(fams_)]
            row[f"best_{lab}"] = sub.speedup.max() if len(sub) else np.nan
            row[f"best_{lab}_cfg"] = sub.loc[sub.speedup.idxmax(), "config"] if len(sub) else ""
        row["best_0mm2"] = g[g.area_added_mm2 <= 1e-6].speedup.max()
        row["best_138mm2"] = g[g.area_added_mm2 <= 138 + 1e-6].speedup.max()
        row["best_138mm2_cfg"] = g.loc[g[g.area_added_mm2 <= 138 + 1e-6].tokens_per_s.idxmax(), "config"]
        cm.append(row)
cm = pd.DataFrame(cm)
cm.to_csv(os.path.join(OUT, "report_cross_model.csv"), index=False)

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
models = ["llama3.1-8b", "qwen2.5-7b", "deepseek-v2-lite", "llama3-70b"]
for ax, (reg, title) in zip(axes, REG):
    sub = cm[cm.regime == reg].set_index("model").loc[models]
    x = np.arange(len(models))
    w = 0.26
    ax.bar(x - w, sub.best_sram, w * 0.92, color=INK2, label="+SRAM only")
    ax.bar(x, sub.best_hbm, w * 0.92, color=S2, label="+HBM only")
    ax.bar(x + w, sub.best_comp, w * 0.92, color=S1, label="Compression only (0 mm²)")
    ax.set_xticks(x, ["L3.1-8B", "Q2.5-7B", "DSV2-Lite", "L3-70B"], fontsize=7.5)
    for xi, v in zip(x, sub.best_comp):
        ax.text(xi + w, v, f"{v:.1f}×", ha="center", va="bottom", fontsize=7)
    ax.axhline(1, color=INK2, lw=1)
    ax.set(title=title.replace(" (2 GPUs)", ""))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Best gated speedup vs BF16")
axes[1].legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_cross_model.png"))
plt.close(fig)

# =================================================================================================
# 5. Batch-cap sensitivity (Regime B, 8B, H100)
# =================================================================================================
mdl, hw = get_model("llama3.1-8b"), get_hw("h100")
best_c = Compression(kv_bits=4, group=64, residual=128, evict_policy="quest", evict_budget=16384)
fp8 = Compression(kv_bits=8, group=0, residual=128)
S = 131072
bb = max_batch(mdl, hw, S, Compression())
t0 = evaluate(mdl, hw, S, bb, Compression(), calib=CALIB)["tokens_per_s"]
cap_rows = []
for cap in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
    r = {"cap": cap}
    for nm, c in (("BF16", Compression()), ("KV8", fp8), ("KV4g64+Quest16k", best_c)):
        b = min(cap, max_batch(mdl, hw, S, c))
        e = evaluate(mdl, hw, S, b, c, calib=CALIB)
        r[f"{nm}_B"], r[f"{nm}_speedup"], r[f"{nm}_tpot"] = b, e["tokens_per_s"] / t0, e["tpot_ms"]
    cap_rows.append(r)
cap = pd.DataFrame(cap_rows)
cap.to_csv(os.path.join(OUT, "report_batch_cap.csv"), index=False)
NUM["regB_maxB_bf16"] = int(bb)
NUM["regB_maxB_int4quest"] = int(max_batch(mdl, hw, S, best_c))
NUM["regB_fixedB3_speedup_int4quest"] = evaluate(mdl, hw, S, 3, best_c, calib=CALIB)["tokens_per_s"] / t0

fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
for nm, c in (("BF16", INK2), ("KV8", S2), ("KV4g64+Quest16k", S1)):
    ax[0].plot(cap.cap, cap[f"{nm}_speedup"], "o-", color=c, lw=1.8, ms=4, label=nm)
    ax[1].plot(cap.cap, cap[f"{nm}_tpot"], "o-", color=c, lw=1.8, ms=4, label=nm)
for a_ in ax:
    a_.axvline(8, color=INK2, lw=1, ls="--")
    a_.set_xscale("log", base=2)
    a_.set_xlabel("Batch cap used by the DSE")
    a_.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
ax[0].text(8.4, ax[0].get_ylim()[1] * 0.92, "DSE cap B ≤ 8", fontsize=7.5, color=INK2)
ax[0].set(ylabel="Throughput vs BF16 @ max B", title="Regime B (128k): headline speedup scales with the cap")
ax[1].set(ylabel="TPOT (ms)", title="Per-token latency at that batch")
ax[0].legend(fontsize=7.5)
fig.savefig(os.path.join(FIG, "fig_batch_cap.png"))
plt.close(fig)

# =================================================================================================
# 6. Crossover: KV share of HBM bytes vs context (B = 8, BF16)
# =================================================================================================
fig, ax = plt.subplots(figsize=(6.4, 3.4))
Ss = 2 ** np.arange(10, 20)
for nm, c in (("llama3.1-8b", S1), ("qwen2.5-7b", S2), ("deepseek-v2-lite", S3), ("llama3-70b", S4)):
    md = get_model(nm)
    hw_ = get_hw("h100", n_chips=8 if nm == "llama3-70b" else 1)
    sh = [evaluate(md, hw_, int(s), 8)["kv_share_of_hbm"] * 100 for s in Ss]
    ax.plot(Ss, sh, "o-", color=c, lw=1.8, ms=4, label=f"{nm}  (S* = {evaluate(md, hw_, 8192, 8)['s_star'] / 1e3:.0f}k)")
ax.axhline(50, color=INK2, lw=1, ls="--")
for s, t in ((8192, "A"), (131072, "B"), (524288, "C")):
    ax.axvline(s, color=GRID, lw=6, zorder=0)
    ax.text(s, 2, t, ha="center", fontsize=9, color=INK2)
ax.set_xscale("log", base=2)
ax.set(xlabel="Context S (tokens)", ylabel="KV share of HBM bytes (%)", ylim=(0, 100),
       title="Weight→KV crossover at B = 8 (BF16): S* is where the curve crosses 50 %")
ax.legend(fontsize=7, loc="lower right")
fig.savefig(os.path.join(FIG, "fig_crossover.png"))
plt.close(fig)

# =================================================================================================
# 7. Strict quality evidence vs lenient, per model (results/sweeps/strict/ from run_dse.py --strict-quality)
# =================================================================================================
st_rows = []
for model in ("llama3.1-8b", "qwen2.5-7b", "deepseek-v2-lite", "llama3-70b"):
    for reg, _ in REG:
        for pol, path in (("lenient", f"{model}_h100"), ("strict", os.path.join("strict", f"{model}_h100"))):
            d = pd.read_csv(os.path.join(SWEEPS, path, f"{reg}_sweep.csv"))
            g = d[d.feasible & d.passes_gate]
            for bud in (0, 138):
                sub = g[g.area_added_mm2 <= bud + 1e-6]
                r = sub.loc[sub.tokens_per_s.idxmax()]
                st_rows.append({"model": model, "regime": reg, "policy": pol, "budget_mm2": bud,
                                "speedup": r.speedup, "config": r.config, "B": int(r.B)})
st = pd.DataFrame(st_rows)
st.to_csv(os.path.join(OUT, "report_strict_vs_lenient.csv"), index=False)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, (reg, title) in zip(axes, REG):
    x = np.arange(len(models))
    for k, (pol, c) in enumerate((("lenient", S1), ("strict", S2))):
        v = [st[(st.model == mm) & (st.regime == reg) & (st.policy == pol) & (st.budget_mm2 == 0)].speedup.iloc[0]
             for mm in models]
        ax.bar(x + (k - 0.5) * 0.36, v, 0.33, color=c, label=f"{pol} quality evidence")
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 0.5) * 0.36, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, ["L3.1-8B", "Q2.5-7B", "DSV2-Lite", "L3-70B"], fontsize=7.5)
    ax.axhline(1, color=INK2, lw=1)
    ax.set(title=title.replace(" (2 GPUs)", ""))
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Best gated 0 mm² speedup")
axes[1].legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_strict.png"))
plt.close(fig)

# =================================================================================================
# 8. Sensitivity drivers (scripts/sensitivity.py -> results/report/sensitivity.csv)
# =================================================================================================
sens = pd.read_csv(os.path.join(OUT, "sensitivity.csv"))
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
order = list(dict.fromkeys(sens.perturbation))
for ax, (reg, title) in zip(axes, REG):
    sub = sens[sens.regime == reg].set_index("perturbation").loc[order]
    base_v = sub.loc["Baseline (default)", "speedup_0mm2"]
    cols = [INK2 if k in ("cost", "behaviour") else (S1 if k == "driver" else INK) for k in sub.kind]
    y = np.arange(len(order))[::-1]
    ax.barh(y, sub.speedup_0mm2, color=cols, height=0.65)
    ax.axvline(base_v, color=INK, lw=1, ls="--")
    for yi, v in zip(y, sub.speedup_0mm2):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=6.5)
    ax.set_xlim(0, sub.speedup_0mm2.max() * 1.25)
    ax.set(title=title, xlabel="Best gated 0 mm² speedup")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(np.arange(len(order))[::-1], order, fontsize=7)
fig.suptitle("Sensitivity of the 0 mm² recommendation (grey: cost/behaviour constants, blue: drivers)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_sensitivity.png"))
plt.close(fig)

json.dump(NUM, open(os.path.join(OUT, "report_numbers.json"), "w"), indent=2, default=float)
pd.set_option("display.width", 220)
print(json.dumps(NUM, indent=2, default=float))
print(fam.to_string())
print(iso.to_string())
print(rob.to_string())
print(cm.drop(columns=[c for c in cm.columns if c.endswith("_cfg")]).round(3).to_string())
print(cv.round(3).to_string())
print(cap.round(2).to_string())
print(st.to_string())
