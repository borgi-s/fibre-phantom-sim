"""Side-by-side comparison of reconstructions (same crop, one grey scale) plus a metrics table.

usage: 11_compare_runs.py <recon dir> <out.png> <title> <run1> <run2> ...
Each run dir needs slices.npz and summary.json (from recon261008.py).
The crop is the middle cross-section, 250 x 250 voxels (0.5 mm) from the cube interior,
plus the side cut along the beam. Metrics are computed in recon261008.py inside the support:
contrast-to-noise (fibre mean - resin mean) / resin std, fibre fraction (Otsu), and the
fraction of voxels darker than half the resin level ("void-like").
"""
import json
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rd, out, title, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
data = []
for r in runs:
    s = np.load(f"{rd}/{r}/slices.npz")
    j = json.load(open(f"{rd}/{r}/summary.json", encoding="utf-8"))
    xy = sorted([k for k in s.files if k.startswith("xy_")], key=lambda k: int(k[3:]))
    mid = s[xy[len(xy) // 2]]
    data.append((r, mid[175:425, 175:425], s["yz_mid"][:, 175:425], j))
ref = np.concatenate([d[1].ravel() for d in data])
lo, hi = np.percentile(ref, [1, 99.5])
n = len(data)
fig, ax = plt.subplots(2, n, figsize=(4.2 * n, 9.5), squeeze=False, gridspec_kw={"height_ratios": [1, 1.3]})
rows = []
for i, (r, crop, side, j) in enumerate(data):
    st = j["stats"]
    ax[0, i].imshow(crop, cmap="gray", vmin=lo, vmax=hi)
    ax[0, i].set_title(f"{r}\ncontrast/noise {st['cnr']:.2f}, fibres {st['fibre_fraction']:.2f}, void-like {st['void_like_fraction']:.3f}",
                       fontsize=9)
    ax[1, i].imshow(side, cmap="gray", vmin=lo, vmax=hi, aspect="auto")
    ax[1, i].set_title("side cut (beam runs downwards)", fontsize=9)
    for a in ax[:, i]:
        a.set_xticks([]); a.set_yticks([])
    rows.append({"run": r, "wz": j["wz"], "noise_var": j["noise_var"], "stop_it": j["stop_it"], "solve_s": round(j["solve_s"]),
                 **{k: st[k] for k in ("cnr", "fibre_fraction", "void_like_fraction", "resin_std")}})
ax[0, 0].text(0, -0.25, "0.5 mm x 0.5 mm crop of the middle cross-section", transform=ax[0, 0].transAxes, fontsize=9)
fig.suptitle(title, fontsize=13)
plt.tight_layout(rect=(0, 0, 1, 0.95))
plt.savefig(out, dpi=75)
json.dump(rows, open(out.replace(".png", ".json"), "w", encoding="utf-8"), indent=1)
for row in rows:
    print(row)
