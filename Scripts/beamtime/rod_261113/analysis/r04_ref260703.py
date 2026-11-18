"""Same-magnification reference: 260703 cube (M ~9) recon next to run-3 V0. Prints the .pt layout, then plots
a mid xy slice crop (0.6 mm) of each, raw and high-pass, plus a beam section."""
import os
import sys

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

pt, R, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
# the project's own 260703 recon (written by Regenerate_paper_figures / the recon notebook); it pickles numpy
# scalars, so weights_only cannot load it
obj = torch.load(pt, map_location="cpu", weights_only=False)
if isinstance(obj, dict):
    print({k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in obj.items()})
    vol = next(v for v in obj.values() if hasattr(v, "ndim") and v.ndim == 3)
else:
    vol = obj
vol = vol.squeeze().float().numpy() if hasattr(vol, "numpy") else np.asarray(vol, np.float32)
print("volume", vol.shape, float(vol.min()), float(vol.max()))
# beam axis = the axis along which the mean profile has the clearest plateau; assume dim 0 like the CG recons
nz = vol.shape[0]
ref = vol[nz // 2]
pr = vol.mean((1, 2))
print("beam profile (every 10th)", np.round(pr[::max(1, nz // 20)], 4).tolist())
rows = [("260703 cube M 9.06, mid slice (2 um voxel)", ref, vol[:, vol.shape[1] // 2, :])]
for run in runs:
    sl = np.load(os.path.join(R, run, "slices.npz"))
    z = sl["zs"][3]
    rows.append((f"{run} xy depth {float(sl['depth_mm'][3]):+.3f}", sl[f"xy_{z}"].astype(np.float32),
                 sl["xz_mid"].astype(np.float32)))
fig, ax = plt.subplots(len(rows), 4, figsize=(18, 4.6 * len(rows)))
for i, (t, img, xz) in enumerate(rows):
    lo, hi = np.percentile(img, [1, 99.5])
    ax[i, 0].imshow(img, cmap="gray", vmin=lo, vmax=hi)
    ax[i, 0].set_title(t + f" {img.shape}", fontsize=9)
    c0, c1 = img.shape[0] // 2, img.shape[1] // 2
    h = 60 if "260703" not in t else 150
    crop = img[c0 - h:c0 + h, c1 - h:c1 + h]
    ax[i, 1].imshow(crop, cmap="gray", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
    ax[i, 1].set_title("centre ~0.6 mm", fontsize=9)
    hp = img - ndi.gaussian_filter(img, 30 / (2.0 if "260703" in t else 5.0))
    hc = hp[c0 - h:c0 + h, c1 - h:c1 + h]
    ax[i, 2].imshow(hc, cmap="gray", vmin=np.percentile(hc, 1), vmax=np.percentile(hc, 99))
    ax[i, 2].set_title("high-pass sigma 30 um", fontsize=9)
    ax[i, 3].imshow(xz, cmap="gray", aspect="auto", vmin=np.percentile(xz, 1), vmax=np.percentile(xz, 99.5))
    ax[i, 3].set_title("beam (vertical) section", fontsize=9)
for a_ in ax.ravel():
    a_.set_xticks([])
    a_.set_yticks([])
fig.tight_layout()
out = os.path.join(R, "ref260703_vs_" + runs[-1] + ".png")
fig.savefig(out, dpi=75)
print(out)
