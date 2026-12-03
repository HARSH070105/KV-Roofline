#!/usr/bin/env python3
"""Build the lightweight images for the project page: docs/img/<name>.webp (1000 px wide, shown on the page) and
docs/img/full/<name>.webp (1900 px wide, loaded only when a figure is tapped to zoom). Also writes docs/img/sizes.json
(width/height of the page images, used to avoid layout shift).

  pip install pillow
  python analysis/export_png.py && python analysis/export_site_images.py
"""
import json
import os

from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
P = os.path.join(ROOT, "docs", "figures", "png")
R = os.path.join(ROOT, "results")
SRC = {k: os.path.join(P, f"fig_{k}.png") for k in
       ["overview", "pipeline", "worked_example", "verdict", "roofline", "crossover", "family_speedup", "laws_sram",
        "laws_switch", "laws_amdahl", "comp_validation", "m5_tpot", "m5_decomp", "m5_layout", "m5_quest", "quality_v2",
        "iso_area", "cross_model", "sensitivity", "strict", "batch_cap", "val_hbm", "val_tpot"]}
SRC.update({
    "decomposition_h100": os.path.join(R, "frontier", "ws2_fig1_decomposition_h100.png"),
    "decomposition_b200": os.path.join(R, "frontier", "ws2_fig1_decomposition_b200.png"),
    "eviction_sram": os.path.join(R, "frontier", "ws2_fig3_eviction_sram_llama3.1-8b.png"),
    "hypervolume": os.path.join(R, "hypervolume", "ws3_hypervolume.png"),
    "bottleneck_map": os.path.join(R, "cuda_ceiling", "exp2_phase_llama3.1-8b.png"),
    "pareto_8k": os.path.join(R, "sweeps", "llama3.1-8b_h100", "A_short_medium_pareto.png"),
    "pareto_128k": os.path.join(R, "sweeps", "llama3.1-8b_h100", "B_long_pareto.png"),
    "pareto_512k": os.path.join(R, "sweeps", "llama3.1-8b_h100", "C_ultra_long_pareto.png"),
})
out, full = os.path.join(ROOT, "docs", "img"), os.path.join(ROOT, "docs", "img", "full")
os.makedirs(full, exist_ok=True)
sizes, total = {}, 0
for k, src in SRC.items():
    im = Image.open(src).convert("RGB")
    for width, d, q in ((1000, out, 80), (1900, full, 78)):
        w = min(width, im.width)
        r = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
        path = os.path.join(d, k + ".webp")
        r.save(path, "WEBP", quality=q, method=6)
        total += os.path.getsize(path) if d == out else 0
        if d == out:
            sizes[k] = [r.width, r.height]
json.dump(sizes, open(os.path.join(out, "sizes.json"), "w"))
print(f"{len(SRC)} figures; page images total {total / 1e3:.0f} KB")
