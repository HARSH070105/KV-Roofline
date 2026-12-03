#!/usr/bin/env python3
"""Import a results_<tag>.zip produced by notebooks/colab_gpu_runs.ipynb and re-run its validation.

  python scripts/import_colab.py results_colab_t4.zip
"""
import json
import os
import subprocess
import sys
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
z = zipfile.ZipFile(sys.argv[1])
names = [n for n in z.namelist() if n != "GPU.txt" and not n.startswith(("/", ".."))]
info = z.read("GPU.txt").decode() if "GPU.txt" in z.namelist() else ""
for n in names:
    dst = os.path.join(ROOT, n)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if n.endswith(".jsonl") and os.path.exists(dst):          # run logs: append, never overwrite
        open(dst, "ab").write(z.read(n))
    else:
        open(dst, "wb").write(z.read(n))
tag = next(n.split("_summary")[0].split("/")[-1] for n in names if n.endswith("_summary.json"))
hw = [l.split("hw=")[1].split()[0] for l in info.splitlines() if "hw=" in l][0]
print(f"imported {len(names)} files: tag={tag} hw={hw}\n{info}")
subprocess.run([sys.executable, os.path.join(ROOT, "analysis", "m5_validation.py"), "--tag", tag, "--hw", hw], check=True,
               stdout=subprocess.DEVNULL)
s = json.load(open(os.path.join(ROOT, "results", "m5", f"{tag}_summary.json")))
print("leave-one-model-out TPOT MAPE:", {k: round(v["mape_leave_one_model_out"], 1) for k, v in s["tiers"].items()
                                         if "mape_leave_one_model_out" in v})
