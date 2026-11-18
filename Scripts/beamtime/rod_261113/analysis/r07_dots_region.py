"""Zoom on the dotted (fibres along the beam) region below the crack, all 5 stored depths, vs the 260703 cube
at the same physical scale (0.5 mm crops; run 3 5 um voxels, cube 2 um voxels)."""
import os
import sys

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

pt, R, run, r0, c0 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sl = np.load(os.path.join(R, run, "slices.npz"))
obj = torch.load(pt, map_location="cpu", weights_only=False)  # the project's own 260703 recon
vol = obj["tensor"].squeeze().float().numpy()
fig, ax = plt.subplots(2, 5, figsize=(22, 9))
for i, z in enumerate(sl["zs"]):
    im = sl[f"xy_{z}"].astype(np.float32)[r0:r0 + 100, c0:c0 + 100]
    ax[0, i].imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.5))
    ax[0, i].set_title(f"{run} depth {float(sl['depth_mm'][i]):+.3f} mm, 0.5 mm crop", fontsize=9)
nz = vol.shape[0]
for i, f in enumerate([0.3, 0.4, 0.5, 0.6, 0.7]):
    im = vol[int(f * nz), 200:450, 200:450]
    ax[1, i].imshow(im, cmap="gray", vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.5))
    ax[1, i].set_title(f"260703 cube, slice {int(f * nz)}, 0.5 mm crop", fontsize=9)
for a_ in ax.ravel():
    a_.set_xticks([])
    a_.set_yticks([])
fig.tight_layout()
out = os.path.join(R, f"dots_{run}_{r0}_{c0}.png")
fig.savefig(out, dpi=70)
print(out)
