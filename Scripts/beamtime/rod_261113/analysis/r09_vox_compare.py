"""Same physical 0.5 mm crop (below the crack) in two runs with different slab voxel size."""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1]
runs = sys.argv[2:]
fig, ax = plt.subplots(1, len(runs), figsize=(6 * len(runs), 6))
for i, run in enumerate(runs):
    s = json_vox = None
    sl = np.load(os.path.join(R, run, "slices.npz"))
    z = sl["zs"][3]
    im = sl[f"xy_{z}"].astype(np.float32)
    f = im.shape[0] / 340.0  # 340 px = 1.7 mm at 5 um
    r0, c0, w = int(185 * f), int(130 * f), int(100 * f)
    cr = im[r0:r0 + w, c0:c0 + w]
    ax[i].imshow(cr, cmap="gray", vmin=np.percentile(cr, 1), vmax=np.percentile(cr, 99.5))
    ax[i].set_title(f"{run} depth {float(sl['depth_mm'][3]):+.3f} mm, {5.0 / f:.1f} um voxels", fontsize=10)
    ax[i].set_xticks([])
    ax[i].set_yticks([])
fig.tight_layout()
out = os.path.join(R, "vox_compare_" + runs[-1] + ".png")
fig.savefig(out, dpi=80)
print(out)
