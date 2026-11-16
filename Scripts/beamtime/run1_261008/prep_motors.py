"""Collect per-image motor positions of the 261008 run into motors.npz.

Keys: T{t}_e{EE}_{ys,zs,yd,zd} as (21, 21) arrays indexed [iz, iy] (same as the
proj_*.npy stacks from load261008.py), plus flat_{...} and cflat medians.
"""
import json
import sys

import numpy as np

D = sys.argv[1]
meta = json.load(open(f"{D}/meta.json", encoding="utf-8"))
out = {}
for m in meta:
    if "iy" not in m:
        continue
    key = "flat" if m["tag"] == "Flat" else f"{m['tag'].replace('Proj_', '')}_e{m['exp']:02d}"
    for k in ("ys", "zs", "yd", "zd", "xs", "xd"):
        arr = out.setdefault(f"{key}_{k}", np.full((21, 21), np.nan))
        arr[m["iz"], m["iy"]] = m[k]
for k, v in out.items():
    assert np.isfinite(v).all(), k
np.savez(f"{D}/motors.npz", **out)
print(len(out), "arrays; T1_e30 ys range", out["T1_e30_ys"].min(), out["T1_e30_ys"].max())
