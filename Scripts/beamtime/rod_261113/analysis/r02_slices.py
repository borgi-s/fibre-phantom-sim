"""Run-3 recon slices at full resolution: per volume one xy slice (whole bar) + 0.6 mm crop, next to the
shift-and-add refocus at the same depth (agent stack, central-view pixel 55 um / M')."""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

R, tag, k = sys.argv[1], sys.argv[2], int(sys.argv[3])  # recon dir, run suffix, which of the 5 slices
NPY = os.path.join(os.path.dirname(R.rstrip("\\/")), "npy")
meta = json.load(open(os.path.join(NPY, "refocus_meta.json"), encoding="utf-8"))
dep = np.array(meta["depths_mm"])
fig, ax = plt.subplots(4, 4, figsize=(18, 18))
for i, v in enumerate(["V0", "V1", "V2", "V3"]):
    sl = np.load(os.path.join(R, f"{v}_{tag}", "slices.npz"))
    z = sl["zs"][k]
    img = sl[f"xy_{z}"].astype(np.float32)
    d = float(sl["depth_mm"][k])
    lo, hi = np.percentile(img[img != 0], [1, 99.5])
    ax[i, 0].imshow(img, cmap="gray", vmin=lo, vmax=hi)
    ax[i, 0].set_title(f"{v} recon, depth {d:+.3f} mm (5 um vox, 1.7 mm box)", fontsize=10)
    c = img.shape[0] // 2
    crop = img[c - 60:c + 60, c - 60:c + 60]
    ax[i, 1].imshow(crop, cmap="gray", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5))
    ax[i, 1].set_title("recon centre 0.6 mm", fontsize=10)
    hp = img - ndi.gaussian_filter(img, 6)
    hc = hp[c - 60:c + 60, c - 60:c + 60]
    ax[i, 2].imshow(hc, cmap="gray", vmin=np.percentile(hc, 1), vmax=np.percentile(hc, 99))
    ax[i, 2].set_title("recon centre, high-pass (sigma 30 um)", fontsize=10)
    st = np.load(os.path.join(NPY, f"stackhalves_{v}.npy"), mmap_mode="r")
    j = int(np.argmin(np.abs(dep - d)))
    rf = np.asarray(st[:, j]).astype(np.float32).mean(0)
    pxum = 55.0 / meta["Mp"][j]
    h = int(round(300 / pxum))
    rc = rf[128 - h:128 + h, 128 - h:128 + h]
    rh = rc - ndi.gaussian_filter(rc, 30 / pxum)
    ax[i, 3].imshow(rh, cmap="gray", vmin=np.percentile(rh, 1), vmax=np.percentile(rh, 99))
    ax[i, 3].set_title(f"shift-and-add refocus d {dep[j]:+.2f}, centre 0.6 mm, high-pass", fontsize=10)
for a_ in ax.ravel():
    a_.set_xticks([])
    a_.set_yticks([])
fig.tight_layout()
out = os.path.join(R, f"slices_{tag}_k{k}.png")
fig.savefig(out, dpi=80)
print(out)
