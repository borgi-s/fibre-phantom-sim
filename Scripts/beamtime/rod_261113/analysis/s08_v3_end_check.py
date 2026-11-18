"""Does V3 reach the source-side rod end? High-pass slices V3 vs V0 at d = -6 .. -3 mm, plus split-half
signal fraction (NCC of the two independent view halves) vs depth for all volumes.

Usage: python -I s08_v3_end_check.py OUTDIR
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

OUT = sys.argv[1]
NPY = os.path.join(OUT, "npy")
rm = json.load(open(os.path.join(NPY, "refocus_meta.json"), encoding="utf-8"))
depths = np.array(rm["depths_mm"])
ROI = (slice(88, 168), slice(88, 168))  # central 80 px = 0.46 mm (fully sampled to |d| ~ 1.6 mm, mostly sampled beyond)


def hp(im, s=4.0):
    return im - ndi.gaussian_filter(im, s)


def idx(d):
    return int(np.argmin(np.abs(depths - d)))


H = {v: np.load(os.path.join(NPY, f"stackhalves_{v}.npy")).astype(np.float32) for v in ("V0", "V1", "V2", "V3")}
# split-half NCC (real structure common to both halves) vs depth
shn = {}
for v, h in H.items():
    c = []
    for j in range(len(depths)):
        a = hp(h[0, j])[ROI].ravel(); b = hp(h[1, j])[ROI].ravel()
        a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
        c.append(float((a * b).mean()))
    shn[v] = c
fig, ax = plt.subplots(2, 5, figsize=(21, 9))
for i, v in enumerate(("V0", "V3")):
    st = H[v].mean(0)
    for k, d in enumerate((-6.0, -5.0, -4.5, -4.0, -3.0)):
        h = hp(st[idx(d)])
        vv = np.percentile(np.abs(h[64:192, 64:192]), 99)
        ax[i, k].imshow(h, cmap="gray", vmin=-vv, vmax=vv)
        ax[i, k].set_title(f"{v} high-pass d={d:+.1f} mm")
        ax[i, k].axis("off")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig40_V3_vs_V0_upstream_slices.png"), dpi=80); plt.close(fig)
fig, a = plt.subplots(figsize=(8, 4.5))
for v, c in shn.items():
    a.plot(depths, c, label=v)
a.set_xlabel("depth mm (+ = towards detector)"); a.set_ylabel("NCC even vs odd view halves (high-pass, 0.46 mm ROI)")
a.set_title("Split-half structure fraction vs depth"); a.grid(alpha=0.3); a.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig41_splithalf_ncc_vs_depth.png"), dpi=110); plt.close(fig)
out = {v: {str(d): round(c[idx(d)], 3) for d in (-6.0, -5.0, -4.5, -4.0, -3.5, -3.0, -2.0, 0.0, 0.5, 2.0, 4.0, 6.0)} for v, c in shn.items()}
json.dump(out, open(os.path.join(OUT, "splithalf_ncc.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))
