"""Sharpness vs depth of a refocus mosaic (07_refocus_stacks.py output).

Sharpness = std of a band-pass (gauss 1 px minus gauss 4 px) over the central 60% of the mosaic.
usage: refocus_sharpness.py <refocus dir> [EXP]
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

d = sys.argv[1]
exp = int(sys.argv[2]) if len(sys.argv) > 2 else 30
mos = np.load(os.path.join(d, f"mosaic_e{exp:02d}.npy"))
meta = json.load(open(os.path.join(d, "stack_meta.json"), encoding="utf-8"))
dep = np.array(meta["depth_um"])
n, H, W = mos.shape
r = slice(int(0.2 * H), int(0.8 * H))
c = slice(int(0.2 * W), int(0.8 * W))
s = np.array([np.std((ndi.gaussian_filter(m, 1) - ndi.gaussian_filter(m, 4))[r, c]) for m in mos])
sn = (s - s.min()) / (s.max() - s.min())
out = dict(depth_um=dep.tolist(), sharp=s.tolist(), sharp_norm=sn.tolist())
json.dump(out, open(os.path.join(d, "sharpness.json"), "w", encoding="utf-8"), indent=1)
for z, v, w in zip(dep, s, sn):
    print(f"{z:9.1f} um  {v:.5f}  {w:.3f}  " + "#" * int(round(40 * w)))
