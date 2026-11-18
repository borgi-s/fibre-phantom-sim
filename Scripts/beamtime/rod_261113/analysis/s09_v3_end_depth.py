"""Locate the source-side rod end in V3: bar-wall edge contrast and interior mean vs depth (-6.5 .. -4 mm).

Wall contrast: mean high-pass value in a band just inside the left and right walls minus just outside,
at rows 100-160 (walls located at d = -4.5 mm). Also the raw refocus mean in the central 0.46 mm ROI.
Usage: python -I s09_v3_end_depth.py OUTDIR
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

OUT = sys.argv[1]
NPY = os.path.join(OUT, "npy")
rm = json.load(open(os.path.join(NPY, "refocus_meta.json"), encoding="utf-8"))
depths = np.array(rm["depths_mm"])
out = {}
for v in ("V3", "V2", "V0"):
    st = np.load(os.path.join(NPY, f"stackhalves_{v}.npy")).astype(np.float32).mean(0)
    rows = []
    for j in np.where(depths <= -3.95)[0]:
        im = st[j]
        h = im - ndi.gaussian_filter(im, 8)
        p = h[100:160].mean(0)
        g = np.gradient(ndi.gaussian_filter1d(p, 1.0))
        wall = float(np.max(g[14:110]) + np.max(-g[146:243]))  # rise at the left wall + fall at the right wall
        rows.append((float(depths[j]), round(wall, 4), round(float(im[88:168, 88:168].mean()), 4)))
    out[v] = rows
    print(v, rows)
json.dump(out, open(os.path.join(OUT, "v3_end_depth.json"), "w", encoding="utf-8"), indent=0)
