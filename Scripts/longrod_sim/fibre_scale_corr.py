"""Fibre-scale score for the long-rod runs: correlation with GT of the mid cross-section after removing
structure larger than the fibres (subtract a Gaussian blur, sigma 12 um = 6 px), inside the rod (10 px margin).

usage: fibre_scale_corr.py <results dir> <run> [<run> ...]
"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi

rd, runs = sys.argv[1], sys.argv[2:]
for r in runs:
    s = np.load(f"{rd}/{r}/slices.npz")
    a, g = s["rec_xy"].astype(np.float64), s["gt_xy"].astype(np.float64)
    n = g.shape[0]
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2.0
    m = np.hypot(yy, xx) <= 250 - 10  # rod radius 500 um = 250 px at 2 um
    hp = lambda v: v - ndi.gaussian_filter(v, 6)
    c_hp = np.corrcoef(hp(a)[m], hp(g)[m])[0, 1]
    c_all = np.corrcoef(a[m], g[m])[0, 1]
    j = json.load(open(f"{rd}/{r}/summary.json", encoding="utf-8"))
    print(f"{r:16s} corr(mid slice) {c_all:.3f}  fibre-scale corr {c_hp:.3f}  core corr {j['metrics']['corr']:.3f}")
