"""Small slice crops for the split-half comparison figure. Usage: python -I r14_splithalf_crops.py results OUT.npz"""
import os
import sys

import numpy as np
from scipy import ndimage as ndi

R, OUT = sys.argv[1:3]
runs = {"s0": ("V0_r10_bg17_h0", "recon.npy"), "s1": ("V0_r10_bg17_h1", "recon.npy"), "sF": ("V0_r10_bg17", "recon.npy"),
        "j0": ("J4_f10_h0", "slab_V0.npy"), "j1": ("J4_f10_h1", "slab_V0.npy"), "jF": ("J4_f10", "slab_V0.npy")}
k = 144  # 0.6 * 240, as r06_splithalf
cy, cx, h = 170, 170, 83
d = {}
for key, (r, f) in runs.items():
    v = np.load(os.path.join(R, r, f), mmap_mode="r")[k - 6:k + 7].astype(np.float32)
    raw = v[6]
    bp = (ndi.gaussian_filter(v, (0, 1.0, 1.0)) - ndi.gaussian_filter(v, (0, 6.0, 6.0)))[6]
    d[f"{key}_raw"] = raw[cy - h:cy + h, cx - h:cx + h]
    d[f"{key}_band"] = bp[cy - h:cy + h, cx - h:cx + h]
np.savez_compressed(OUT, k=k, cy=cy, cx=cx, h=h, **d)
print("ok", OUT)
