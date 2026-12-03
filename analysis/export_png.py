#!/usr/bin/env python3
"""Rasterise the report's PDF figures to docs/figures/png/ so they render in the README, the markdown report,
a web page or slides (GitHub does not display PDF images inline).

  pip install pymupdf
  python analysis/export_png.py [dpi]
"""
import os
import sys

import fitz  # pymupdf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "docs", "figures")
DST = os.path.join(SRC, "png")
dpi = int(sys.argv[1]) if len(sys.argv) > 1 else 200
os.makedirs(DST, exist_ok=True)
n = 0
for f in sorted(os.listdir(SRC)):
    if f.endswith(".pdf"):
        page = fitz.open(os.path.join(SRC, f))[0]
        page.get_pixmap(dpi=dpi).save(os.path.join(DST, f[:-4] + ".png"))
        n += 1
print(f"wrote {n} PNGs to {DST}")
