"""Split-half test (even / odd checkerboard views): fibre-scale agreement of two independent half-data recons.
Usage: python -I r06_splithalf.py DIR run_h0 run_h1 [run_full]   (recon.npy + mask_pass2.npy in each run dir)
Prints high-pass correlation per lateral band and depth, and the implied reliability of the full recon
(Spearman-Brown 2 rho / (1 + rho)); saves a figure with matching slices."""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

R, h0, h1 = sys.argv[1:4]
full = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
VOLN = sys.argv[5] if len(sys.argv) > 5 else "V0"  # joint runs: slab_<VOLN>.npy + <VOLN>/mask_pass2.npy


def ld(run, mmap=None):
    p = os.path.join(R, run, "recon.npy")
    if not os.path.exists(p):
        p = os.path.join(R, run, f"slab_{VOLN}.npy")
    return np.load(p, mmap_mode=mmap)


def ldm(run):
    p = os.path.join(R, run, "mask_pass2.npy")
    if not os.path.exists(p):
        p = os.path.join(R, run, VOLN, "mask_pass2.npy")
    return np.load(p).astype(bool)


x0 = ld(h0).astype(np.float32)
x1 = ld(h1).astype(np.float32)
m = ldm(h0) & ldm(h1)
core = ndi.binary_erosion(m, iterations=12)  # 60 um inside the walls
nz = x0.shape[0]
k0, k1 = int(0.15 * nz), int(0.85 * nz)


def band(v, lo, hi):  # lateral band-pass (sigma in voxels of 5 um), per slice
    return ndi.gaussian_filter(v, (0, lo, lo)) - ndi.gaussian_filter(v, (0, hi, hi))


res = {}
for name, (lo, hi) in {"fibre 5-30 um": (1.0, 6.0), "fine 5-15 um": (1.0, 3.0), "coarse 15-50 um": (3.0, 10.0)}.items():
    a, b = band(x0[k0:k1], lo, hi)[:, core], band(x1[k0:k1], lo, hi)[:, core]
    rho = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    res[name] = {"rho_half": rho, "reliability_full": 2 * rho / (1 + rho)}
a, b = band(x0, 1.0, 6.0), band(x1, 1.0, 6.0)
prof = [float(np.corrcoef(a[k][core], b[k][core])[0, 1]) for k in range(0, nz, 10)]
res["rho_by_depth_every10"] = [round(v, 3) for v in prof]
print(json.dumps(res, indent=1))
tag = h0 if VOLN == "V0" else f"{h0}_{VOLN}"
json.dump(res, open(os.path.join(R, f"splithalf_{tag}.json"), "w", encoding="utf-8"), indent=1)
k = int(0.6 * nz)
c = x0.shape[1] // 2
imgs = [(h0, x0[k]), (h1, x1[k])]
if full:
    imgs.append((full, ld(full, "r")[k].astype(np.float32)))
fig, ax = plt.subplots(1, len(imgs), figsize=(6 * len(imgs), 6))
for i, (t, im) in enumerate(imgs):
    cr = (im - ndi.gaussian_filter(im, 6))[c - 60:c + 60, c - 60:c + 60]
    ax[i].imshow(cr, cmap="gray", vmin=np.percentile(cr, 1), vmax=np.percentile(cr, 99))
    ax[i].set_title(f"{t}, slice {k}, centre 0.6 mm, high-pass", fontsize=10)
    ax[i].set_xticks([])
    ax[i].set_yticks([])
fig.suptitle(f"split-half fibre-scale rho {res['fibre 5-30 um']['rho_half']:.3f}")
fig.tight_layout()
out = os.path.join(R, f"splithalf_{tag}.png")
fig.savefig(out, dpi=80)
print(out)
