"""Quick look at a reconstruction: 5 cross-sections + two side cuts + support, one grey scale."""
import json
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

run_dir, out = sys.argv[1], sys.argv[2]
s = np.load(f"{run_dir}/slices.npz")
summ = json.load(open(f"{run_dir}/summary.json", encoding="utf-8"))
vox = summ["args"]["vox_um"]
xy = [k for k in s.files if k.startswith("xy_")]
allv = np.concatenate([s[k].ravel() for k in xy])
lo, hi = np.percentile(allv, [1, 99.5])
fig, ax = plt.subplots(2, 4, figsize=(22, 11))
for a, k in zip(ax.ravel()[:5], xy):
    im = a.imshow(s[k], cmap="gray", vmin=lo, vmax=hi)
    a.set_title(f"cross-section {k[3:]} (of {summ['args']['shape'].split(',')[0]} along beam)")
for a, k, lab in ((ax[1, 1], "xz_mid", "side cut: beam (down) vs z"), (ax[1, 2], "yz_mid", "side cut: beam (down) vs y")):
    a.imshow(s[k], cmap="gray", vmin=lo, vmax=hi, aspect="auto"); a.set_title(lab)
ax[1, 3].plot(summ["history"]["iter"], summ["history"]["obj"]); ax[1, 3].set_yscale("log")
ax[1, 3].set_title(f"objective vs iteration (stopped {summ['stop_rule']} at {summ['stop_it']})")
fig.colorbar(im, ax=ax[0, :].tolist(), fraction=0.02)
st = summ["stats"]
fig.suptitle(f"{summ['args']['run']}: voxel {vox} um, wz {summ['wz']:.3g}, support z {summ['zr']}, fibre fraction {st['fibre_fraction']:.2f}, "
             f"contrast/noise {st['cnr']:.2f}, void-like {st['void_like_fraction']:.3f}", fontsize=13)
plt.savefig(out, dpi=60)
