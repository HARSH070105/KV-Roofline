#!/usr/bin/env python3
"""Schematic and summary figures for the report introduction and verdict.

  python analysis/diagrams.py

Reads results/sweeps/llama3.1-8b_h100/ and results/report/headline_configs.csv (run run_dse.py and
headline_table.py first). Writes docs/figures/fig_overview.pdf, fig_pipeline.pdf, fig_worked_example.pdf,
fig_verdict.pdf and results/report/worked_example.csv.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "docs", "figures")
RES = os.path.join(ROOT, "results", "sweeps", "llama3.1-8b_h100")
REP = os.path.join(ROOT, "results", "report")

BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PALE = {BLUE: "#e3eefb", ORANGE: "#fde9de", GREEN: "#d9f4ed", PURPLE: "#e8e3fa", INK2: "#f1f1f1"}
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.edgecolor": INK2, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.05})


def box(ax, x, y, w, h, text="", color=INK2, fs=8.5, bold=False, align="center", fill=True, lw=1.2, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=PALE.get(color, "white") if fill else "white",
                                ec=color, lw=lw))
    if text:
        ha = {"center": "center", "left": "left"}[align]
        tx = x + w / 2 if align == "center" else x + 1.5
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight="bold" if bold else "normal",
                color=tc, linespacing=1.25)


def ortho_arrow(ax, pts, color=INK2, lw=1.35, ls="-", r=1.2):
    """Draw a clean orthogonal polyline with rounded corners and an arrowhead at pts[-1]."""
    verts, codes = [pts[0]], [Path.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = np.array(pts[i - 1], float), np.array(pts[i], float), np.array(pts[i + 1], float)
        d1, d2 = p1 - p0, p2 - p1
        n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if n1 == 0 or n2 == 0:
            continue
        rad = min(r, 0.45 * n1, 0.45 * n2)
        a = p1 - (d1 / n1) * rad
        b = p1 + (d2 / n2) * rad
        verts.extend([tuple(a), tuple(p1), tuple(b)])
        codes.extend([Path.LINETO, Path.CURVE3, Path.CURVE3])
    # stop line slightly short of the tip so the arrowhead sits cleanly at pts[-1]
    pn_1, pn = np.array(pts[-2], float), np.array(pts[-1], float)
    dn = pn - pn_1
    nn = np.linalg.norm(dn)
    tip_base = tuple(pn - (dn / nn) * min(1.3, 0.4 * nn)) if nn > 0 else pts[-1]
    verts.append(tip_base)
    codes.append(Path.LINETO)
    ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=color, lw=lw, ls=ls, capstyle="round", joinstyle="round"))
    ax.add_patch(FancyArrowPatch(tip_base, pts[-1], arrowstyle="-|>", mutation_scale=10.5, color=color, lw=lw, shrinkA=0, shrinkB=0))


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    if os.environ.get("DIAG_PREVIEW"):
        fig.savefig(os.path.join(os.environ["DIAG_PREVIEW"], f"{name}.png"), dpi=220)
    plt.close(fig)


def arrow(ax, p, q, color=INK2, lw=1.4, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------------------------------------------------
def overview():
    fig, ax = canvas(7.6, 3.65, 104, 49)
    ax.set_ylim(-2.5, 48.5)
    # column headings
    for x, t in ((1, "THE BOTTLENECK"), (38.5, "THREE ARCHITECTURAL LEVERS"), (76.5, "OUR QUESTION")):
        ax.text(x, 46.2, t, fontsize=7.8, fontweight="bold", color=INK2)

    # left column: HBM (x=1..32) + compute strip at bottom
    box(ax, 1, 5.5, 31, 38.5, color=INK2, fill=False, lw=1.2)
    ax.text(16.5, 41.3, "HBM (80 GB)", ha="center", fontsize=8.6, fontweight="bold")
    box(ax, 3.2, 24.5, 26.6, 13.5, "Weights  15 GB\nshared by the whole batch", BLUE, fs=7.7)
    box(ax, 3.2, 9.0, 26.6, 13.5, "KV cache  17 GB / seq.\ngrows with context (128k)", ORANGE, fs=7.7)
    ax.text(16.5, 6.9, "every token reads all of it", ha="center", fontsize=7.3, style="italic", color=INK2)
    box(ax, 1, -2.0, 31, 6.0, "GPU compute: uses 1\u201315 FLOP/B\n(tensor-core ridge: 295)", INK2, fs=7.2)

    # middle column: three levers aligned vertically (x=38.5..68.5)
    levers = [
        ("More on-chip SRAM", "+263 mm² per GB\nholds only bytes that fit", BLUE, 32.5, 39.0),
        ("More HBM stacks", "+69 mm² per stack\nadds bandwidth & capacity", GREEN, 19.0, 25.0),
        ("Compress KV cache", "0 mm², but accuracy cost\nfewer bits & tokens read", ORANGE, 5.5, 11.5),
    ]
    for title, sub, c, y, _ in levers:
        box(ax, 38.5, y, 30.0, 11.5, "", c, lw=1.25)
        ax.text(40.1, y + 8.3, title, fontsize=8.2, fontweight="bold", va="center")
        ax.text(40.1, y + 3.6, sub, fontsize=7.25, va="center", color=INK, linespacing=1.3)

    # Orthogonal L-bend arrows from levers -> target bottleneck components (left)
    # 1. SRAM -> Weights box (top-right side, horizontal -> slight L-bend into Weights)
    ortho_arrow(ax, [(38.5, 38.25), (35.2, 38.25), (35.2, 31.25), (30.1, 31.25)], color=BLUE, lw=1.35)
    # 2. HBM stacks -> HBM container right wall (pure horizontal!)
    ortho_arrow(ax, [(38.5, 24.75), (32.3, 24.75)], color=GREEN, lw=1.35)
    # 3. Compress KV -> KV cache box (horizontal -> L-bend into KV cache)
    ortho_arrow(ax, [(38.5, 11.25), (35.2, 11.25), (35.2, 15.75), (30.1, 15.75)], color=ORANGE, lw=1.35)

    # Orthogonal merge bus from all 3 levers -> OUR QUESTION (x=68.5 -> bus x=72.5 -> x=76.5)
    bus_x = 72.5
    ys_mid = [38.25, 24.75, 11.25]
    for ym in ys_mid:
        ax.plot([68.6, bus_x], [ym, ym], color=INK2, lw=1.15, solid_capstyle="round")
    ax.plot([bus_x, bus_x], [ys_mid[2], ys_mid[0]], color=INK2, lw=1.15, solid_capstyle="round")
    ax.scatter([bus_x], [24.75], s=14, color=INK2, zorder=4)
    ortho_arrow(ax, [(bus_x, 24.75), (74.5, 24.75), (74.5, 32.5), (76.2, 32.5)], color=INK, lw=1.3)

    # right column: question and answer (x=76.5..103)
    box(ax, 76.5, 21.5, 26.5, 22.5, "", INK, lw=1.3)
    ax.text(89.75, 39.8, "Which lever buys the\nmost tokens/s per mm²,", ha="center", fontsize=7.8, fontweight="bold", va="center", linespacing=1.3)
    ax.text(89.75, 29.2, "with perplexity up by\nat most 1%,\nat 8k, 128k and 512k\ncontext?", ha="center", fontsize=7.8, va="center", linespacing=1.35)

    box(ax, 76.5, 5.5, 26.5, 12.5, "", GREEN, lw=1.3)
    ax.text(89.75, 14.3, "Answer: a verdict per\ncontext length", ha="center", fontsize=8.0, fontweight="bold", va="center", linespacing=1.25)
    ax.text(89.75, 8.3, "from a model checked on\nH100 and Apple M5", ha="center", fontsize=7.3, va="center", linespacing=1.25)
    ortho_arrow(ax, [(89.75, 21.5), (89.75, 18.2)], color=INK, lw=1.4)

    save(fig, "fig_overview")


def pipeline():
    fig, ax = canvas(7.4, 2.5, 100, 32)
    steps = [("Inputs", "model shapes\nhardware specs\narea & energy\nquality table", INK2),
             ("kvroofline engine", "two-group roofline,\nfour roofs, SRAM hit rate,\nindex, MoE, MLA, capacity", BLUE),
             ("Sweep", "12,672 designs\n3 contexts\n4 models", BLUE),
             ("Quality gate", "ΔPPL ≤ 1%\nmeasured on\n5 models", ORANGE),
             ("Ranking", "speedup per mm²\nPareto front\nclosed-form laws", GREEN)]
    xs = [0.5, 19.5, 43.5, 63, 82]
    ws = [17, 22.5, 17.5, 17.5, 17.5]
    for (t, sub, c), x, w in zip(steps, xs, ws):
        box(ax, x, 11, w, 19, "", c)
        ax.text(x + w / 2, 26.6, t, ha="center", fontsize=8.6, fontweight="bold", va="center")
        ax.text(x + w / 2, 18.4, sub, ha="center", fontsize=6.7, va="center", linespacing=1.3)
    for i in range(4):
        arrow(ax, (xs[i] + ws[i] + 0.2, 20.5), (xs[i + 1] - 0.2, 20.5), color=INK, lw=1.4)
    box(ax, 0.5, 0.5, 99, 7.5, "", PURPLE)
    ax.text(50, 4.2, "Checked against: H100 byte counters and vLLM  \u00b7  Apple M5 timings, incl. our own Quest kernels  \u00b7  laws L1\u2013L3",
            ha="center", va="center", fontsize=6.6)
    arrow(ax, (50, 8.3), (50, 10.7), color=PURPLE, lw=1.2, style="<|-|>")
    save(fig, "fig_pipeline")


def pick(d, **kw):
    m = pd.Series(True, index=d.index)
    for k, v in kw.items():
        m &= d[k] == v
    return d[m & (d.feasible == True)].sort_values("speedup").iloc[-1]  # noqa: E712


def worked_example():
    d = pd.read_csv(os.path.join(RES, "B_long_sweep.csv"))
    cfgs = [("BF16 KV\n(baseline)", dict(kv_bits=16, evict_policy="none", hbm_extra_stacks=0, sram_extra_mb=0)),
            ("INT8 KV\n+ Quest-16k", dict(kv_bits=8, group=0, evict_policy="quest", evict_budget=16384, hbm_extra_stacks=0, sram_extra_mb=0)),
            ("INT4 g64 KV\n+ Quest-16k", dict(kv_bits=4, group=64, evict_policy="quest", evict_budget=16384, hbm_extra_stacks=0, sram_extra_mb=0))]
    rows = []
    for lab, kw in cfgs:
        r = pick(d, **kw)
        B = r.B
        w, kv = r.w_hbm_gb / B, r.kv_hbm_gb / B
        oth = r.hbm_gb_per_step_chip / B - w - kv
        rows.append(dict(label=lab.replace("\n", " "), B=int(B), weights_gb_per_token=w, kv_gb_per_token=kv,
                         index_and_other_gb_per_token=oth, total_gb_per_token=r.hbm_gb_per_step_chip / B,
                         tokens_per_s=r.tokens_per_s, speedup=r.speedup))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(REP, "worked_example.csv"), index=False)
    print(df.round(2).to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.28))
    x = np.arange(3)
    parts = [("weights_gb_per_token", "Weights", BLUE), ("kv_gb_per_token", "KV cache", ORANGE),
             ("index_and_other_gb_per_token", "Page index, other", PURPLE)]
    bottom = np.zeros(3)
    for col, lab, c in parts:
        v = df[col].values
        a1.bar(x, v, 0.55, bottom=bottom, color=c, label=lab, edgecolor="white", lw=1.5)
        for i in range(3):
            if v[i] > 1.6:
                a1.text(x[i], bottom[i] + v[i] / 2, f"{v[i]:.1f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        bottom += v
    for i in range(3):
        a1.text(x[i], bottom[i] + 0.5, f"{bottom[i]:.1f} GB", ha="center", fontsize=8.5, fontweight="bold")
        a1.text(x[i], -5.6, f"batch {df.B[i]}", ha="center", fontsize=7.5, color=INK2)
    a1.set_xticks(x, df.label.str.replace(" + ", "\n+ ", regex=False).str.replace("(baseline)", "\n(baseline)", regex=False), fontsize=7.6)
    a1.set_ylim(0, 27)
    a1.set_ylabel("HBM traffic per generated token (GB)")
    a1.legend(frameon=False, fontsize=7.5, loc="upper right")
    a1.spines[["top", "right"]].set_visible(False)
    a1.tick_params(axis="x", length=0, pad=3)
    colors = [INK2, GREEN, GREEN]
    a2.bar(x, df.speedup, 0.55, color=[INK2, "#7fd6c2", GREEN])
    for i in range(3):
        a2.text(x[i], df.speedup[i] + 0.15, f"{df.speedup[i]:.2f}×\n{df.tokens_per_s[i]:.0f} tok/s", ha="center", fontsize=8, fontweight="bold", va="bottom")
    a2.set_xticks(x, ["BF16", "INT8\n+Quest", "INT4\n+Quest"], fontsize=7.6)
    a2.set_ylim(0, 8.4)
    a2.set_ylabel("speedup over BF16")
    a2.spines[["top", "right"]].set_visible(False)
    a2.tick_params(axis="x", length=0)
    fig.suptitle("LLaMA-3.1-8B on one H100, 128k-token context: bytes moved per token set the speed", fontsize=9, y=1.02)
    save(fig, "fig_worked_example")


def verdict():
    h = pd.read_csv(os.path.join(REP, "headline_configs.csv"))
    ctxs = ["8k", "128k", "512k"]
    rows = [("+1 GB SRAM", "SRAM +1 GB", 263, "none"),
            ("+2 HBM stacks", "HBM +2 stacks", 138, "none"),
            ("INT8 KV (+ Quest-16k)", "INT8 KV", 0, "INT8 safe*"),
            ("INT4 g64 KV (+ Quest-16k)", "INT4 g64 KV", 0, "borderline*"),
            ("INT8 KV (+ Quest-16k) + 2 stacks", "INT8 KV + 2 stacks", 138, "INT8 safe*"),
            ("INT4 g64 KV (+ Quest-16k) + 2 stacks", "INT4 g64 KV + 2 stacks", 138, "borderline*")]
    M = np.full((len(rows), 3), np.nan)
    for i, (_, key, _, _) in enumerate(rows):
        for j, c in enumerate(ctxs):
            o = key if c == "8k" else key.replace("KV", "KV + Quest-16k", 1) if "KV" in key and "SRAM" not in key else key
            s = h[(h.context == c) & (h.option == o)]
            if len(s):
                M[i, j] = s.speedup.iloc[0]
    cmap = LinearSegmentedColormap.from_list("w2b", ["#f4f8fd", "#9cc3f0", "#257de0", "#0d3f7a"])
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ax.imshow(np.log(M), cmap=cmap, aspect="auto", vmin=np.log(1.0), vmax=np.log(20))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.2f}×", ha="center", va="center", fontsize=9.5, fontweight="bold",
                    color="white" if np.log(v) > np.log(3.2) else INK)
    ax.set_xticks(range(3), [f"{c} tokens" for c in ctxs], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for k in range(1, 3):
        ax.axvline(k - 0.5, color="white", lw=3)
    for k in range(1, len(rows)):
        ax.axhline(k - 0.5, color="white", lw=3)
    ax.axhline(1.5, color=INK, lw=0.8)
    # area and quality columns to the right
    for i, (_, _, a, q) in enumerate(rows):
        ax.text(2.62, i, f"{a} mm²", ha="left", va="center", fontsize=8.3)
        c_q = INK2 if q == "none" else (GREEN if "safe" in q else ORANGE)
        ax.text(3.18, i, q, ha="left", va="center", fontsize=8.3, color=c_q, fontweight="bold")
    ax.text(2.62, -0.95, "added area", fontsize=8, fontweight="bold", color=INK2)
    ax.text(3.18, -0.95, "quality", fontsize=8, fontweight="bold", color=INK2)
    # best marks (slightly inset so borders are never clipped or overlapping)
    for j in range(3):
        i = int(np.nanargmax(M[:, j]))
        ax.add_patch(plt.Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, fill=False, ec=ORANGE, lw=2.2, clip_on=False))
    fig.text(0.01, -0.02, "Speedup over BF16 baseline (LLaMA-3.1-8B, H100; 512k on 2 GPUs); orange frame = highest raw speedup. "
             "*Quest-16k quality at 128k/512k not measured.", fontsize=7.2, color=INK2)
    save(fig, "fig_verdict")


if __name__ == "__main__":
    overview()
    pipeline()
    worked_example()
    verdict()
