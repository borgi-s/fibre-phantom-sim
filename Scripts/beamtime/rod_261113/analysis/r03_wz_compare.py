"""V0 smoothing comparison: xy centre crop (raw and high-pass) and the beam x lab-z section per wz."""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

R = sys.argv[1]
runs = sys.argv[2:]
fig, ax = plt.subplots(len(runs), 3, figsize=(15, 4.6 * len(runs)), gridspec_kw={"width_ratios": [1, 1, 1.4]})
for i, run in enumerate(runs):
    sl = np.load(os.path.join(R, run, "slices.npz"))
    z = sl["zs"][3]
    img = sl[f"xy_{z}"].astype(np.float32)
    c = img.shape[0] // 2
    crop = img[c - 60:c + 60, c - 60:c + 60]
    ax[i, 0].imshow(crop, cmap="gray", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
    ax[i, 0].set_title(f"{run}: xy depth {float(sl['depth_mm'][3]):+.3f} mm, centre 0.6 mm", fontsize=9)
    hp = (img - ndi.gaussian_filter(img, 6))[c - 60:c + 60, c - 60:c + 60]
    ax[i, 1].imshow(hp, cmap="gray", vmin=np.percentile(hp, 1), vmax=np.percentile(hp, 99))
    ax[i, 1].set_title("high-pass (sigma 30 um)", fontsize=9)
    xz = sl["xz_mid"].astype(np.float32)[:, c - 100:c + 100]
    ax[i, 2].imshow(xz, cmap="gray", aspect="auto", vmin=np.percentile(xz, 1), vmax=np.percentile(xz, 99.5))
    ax[i, 2].set_title("beam (vertical, 1.2 mm) x lab z (1.0 mm), mid y", fontsize=9)
for a_ in ax.ravel():
    a_.set_xticks([])
    a_.set_yticks([])
fig.tight_layout()
out = os.path.join(R, "wz_compare_V0.png")
fig.savefig(out, dpi=80)
print(out)
