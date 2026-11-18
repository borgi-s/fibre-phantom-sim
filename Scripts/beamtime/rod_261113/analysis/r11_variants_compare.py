"""Run-3 V0 variant comparison (WLS, central-view drop, long-ray cut, joint 4-volume) against the baseline
V0_r10_bg17 and the 260703 cube, plus joint vs single-volume for V1..V3.
Usage: r11_variants_compare.py <cube.pt> <recon dir>"""
import json
import os
import sys

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

pt, R = sys.argv[1], sys.argv[2]
BASE = "V0_r10_bg17"
V0RUNS = [BASE, "V0_r11_wls", "V0_r13_dc1", "V0_r13_dc2", "V0_r13_dc3", "V0_r13_dc4", "V0_r13_dc6",
          "V0_r12_cutL20", "V0_r12_cutL20_crop20", "J4_f10/V0", "J4_f05/V0"]
R0, C0 = 185, 130  # dotted region (fibres along the beam), 100 px = 0.5 mm


def load(run):
    return np.load(os.path.join(R, run, "slices.npz"))


def band(img, vox_um):
    """fibre-scale band pass: DoG 5 um / 15 um (sigma in voxels)"""
    return ndi.gaussian_filter(img, 5 / vox_um) - ndi.gaussian_filter(img, 15 / vox_um)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


base = load(BASE)
metrics = {}
for run in V0RUNS:
    s = load(run)
    m = {}
    for i, z in enumerate(s["zs"]):
        a = s[f"xy_{z}"].astype(np.float32)
        b = base[f"xy_{z}"].astype(np.float32)
        ba, bb = band(a, 5.0), band(b, 5.0)
        m[f"{float(s['depth_mm'][i]):+.2f}"] = {"corr_band_vs_base": round(corr(ba[40:300, 40:300], bb[40:300, 40:300]), 3),
                                                "band_std_ratio": round(float(ba[40:300, 40:300].std() / bb[40:300, 40:300].std()), 3)}
    metrics[run] = m
    print(run, {k: (v["corr_band_vs_base"], v["band_std_ratio"]) for k, v in m.items()})
with open(os.path.join(R, "variants_compare.json"), "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=1)

obj = torch.load(pt, map_location="cpu", weights_only=False)
vol = obj["tensor"].squeeze().float().numpy()
cube = vol[vol.shape[0] // 2]
del obj, vol

# Figure A: V0 variants. Columns: full mid xy, dots crop mid, dots crop +0.24 mm, beam section.
# One grey scale per column, fixed from the baseline percentiles.
cols = [("xy", 2, None), ("dots", 2, (R0, C0)), ("dots", 3, (R0, C0)), ("xz", None, None)]
rng = []
for kind, iz, rc in cols:
    if kind == "xz":
        ref = base["xz_mid"].astype(np.float32)
    else:
        ref = base[f"xy_{base['zs'][iz]}"].astype(np.float32)
        if rc:
            ref = ref[rc[0]:rc[0] + 100, rc[1]:rc[1] + 100]
    rng.append(np.percentile(ref, [1, 99.5]))
n = len(V0RUNS) + 1
fig, ax = plt.subplots(n, 4, figsize=(15, 3.6 * n))
for i, run in enumerate(V0RUNS):
    s = load(run)
    for j, (kind, iz, rc) in enumerate(cols):
        if kind == "xz":
            im = s["xz_mid"].astype(np.float32)
            ax[i, j].imshow(im, cmap="gray", vmin=rng[j][0], vmax=rng[j][1], aspect="auto")
            continue
        im = s[f"xy_{s['zs'][iz]}"].astype(np.float32)
        if rc:
            im = im[rc[0]:rc[0] + 100, rc[1]:rc[1] + 100]
        ax[i, j].imshow(im, cmap="gray", vmin=rng[j][0], vmax=rng[j][1])
        d = float(s["depth_mm"][iz])
        t = f"{run}  depth {d:+.2f} mm" if j == 0 else f"0.5 mm crop, depth {d:+.2f}"
        if j > 0:
            t += f", band corr {metrics[run][f'{d:+.2f}']['corr_band_vs_base']:.2f}"
        ax[i, j].set_title(t, fontsize=9)
c = cube[200:450, 200:450]
ax[n - 1, 1].imshow(c, cmap="gray", vmin=np.percentile(c, 1), vmax=np.percentile(c, 99.5))
ax[n - 1, 1].set_title("260703 cube, 0.5 mm crop (own scale)", fontsize=9)
ax[n - 1, 0].imshow(cube, cmap="gray", vmin=np.percentile(cube, 1), vmax=np.percentile(cube, 99.5))
ax[n - 1, 0].set_title("260703 cube, mid slice (own scale)", fontsize=9)
for a_ in ax.ravel():
    a_.set_xticks([])
    a_.set_yticks([])
for a_ in (ax[n - 1, 2], ax[n - 1, 3]):
    a_.axis("off")
fig.tight_layout()
outA = os.path.join(R, "variants_V0_compare.png")
fig.savefig(outA, dpi=60)
print(outA)

# Figure B: V1..V3 single-volume final vs joint, mid depth dots crop and full slice, common scale per row
fig, ax = plt.subplots(4, 6, figsize=(22, 15))
for i, v in enumerate(["V0", "V1", "V2", "V3"]):
    runs = [BASE if v == "V0" else f"{v}_final", f"J4_f10/{v}", f"J4_f05/{v}"]
    ref = load(runs[0])
    full = ref[f"xy_{ref['zs'][2]}"].astype(np.float32)
    lo, hi = np.percentile(full, [1, 99.5])
    for j, run in enumerate(runs):
        s = load(run)
        im = s[f"xy_{s['zs'][2]}"].astype(np.float32)
        ax[i, j].imshow(im, cmap="gray", vmin=lo, vmax=hi)
        ax[i, j].set_title(f"{run} mid depth", fontsize=9)
        cr = im[R0:R0 + 100, C0:C0 + 100]
        rc_ = full[R0:R0 + 100, C0:C0 + 100]
        ax[i, 3 + j].imshow(cr, cmap="gray", vmin=np.percentile(rc_, 1), vmax=np.percentile(rc_, 99.5))
        cc = corr(band(im, 5.0)[40:300, 40:300], band(full, 5.0)[40:300, 40:300])
        ax[i, 3 + j].set_title(f"{run} 0.5 mm crop, band corr vs single {cc:.2f}", fontsize=9)
for a_ in ax.ravel():
    a_.set_xticks([])
    a_.set_yticks([])
fig.tight_layout()
outB = os.path.join(R, "joint_vs_single.png")
fig.savefig(outB, dpi=60)
print(outB)
