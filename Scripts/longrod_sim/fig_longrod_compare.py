"""Long-rod simulation: GT vs recon slab (mid cross-section, crop, side cut) per run, plus stop info.

usage: fig_longrod_compare.py <results dir> <out.png> <run> [<run> ...]
Each recon on the GT grey scale (1 to 99.5 percentile of GT inside the rod), recon minus GT below.
"""
import json
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rd, out, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
n = len(runs)
fig, ax = plt.subplots(4, n + 1, figsize=(3.6 * (n + 1), 14), squeeze=False)
s0 = np.load(f"{rd}/{runs[0]}/slices.npz")
gxy = s0["gt_xy"]
lo, hi = np.percentile(gxy[gxy > 0], [1, 99.5])
c = gxy.shape[0] // 2
crop = slice(c - 60, c + 60)
ax[0, 0].imshow(gxy, cmap="gray", vmin=lo, vmax=hi); ax[0, 0].set_title("GT mid cross-section")
ax[1, 0].imshow(gxy[crop, crop], cmap="gray", vmin=lo, vmax=hi); ax[1, 0].set_title("GT crop 240 um")
ax[2, 0].imshow(s0["gt_yz"].T, cmap="gray", vmin=lo, vmax=hi, aspect="auto"); ax[2, 0].set_title("GT side cut (beam ->)")
ax[3, 0].axis("off")
for i, r in enumerate(runs, start=1):
    s = np.load(f"{rd}/{r}/slices.npz")
    j = json.load(open(f"{rd}/{r}/summary.json", encoding="utf-8"))
    m = j["metrics"]
    ax[0, i].imshow(s["rec_xy"], cmap="gray", vmin=lo, vmax=hi)
    ax[0, i].set_title(f"{r}\ncorr {m['corr']:.3f}, stop {j['stop_rule']} it {j['stop_it']}", fontsize=9)
    ax[1, i].imshow(s["rec_xy"][crop, crop], cmap="gray", vmin=lo, vmax=hi)
    ax[2, i].imshow(s["rec_yz"].T, cmap="gray", vmin=lo, vmax=hi, aspect="auto")
    d = (s["rec_xy"] - s["gt_xy"])[crop, crop]
    ax[3, i].imshow(d, cmap="RdBu_r", vmin=-(hi - lo), vmax=hi - lo); ax[3, i].set_title("recon - GT (crop)", fontsize=9)
    sc = j.get("scalar_outer")
    print(r, "corr", round(m["corr"], 4), "rec mean", round(float(s["rec_xy"].mean()), 4), "gt mean",
          round(float(s["gt_xy"].mean()), 4), "stop", j["stop_rule"], j["stop_it"], "scalar", sc,
          "adj", {k: round(v, 4) for k, v in j["block_info"].items() if k.startswith("adj")},
          "final data/pen", j["history"]["data_loss"][-1], j["history"]["pen"][-1])
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
plt.savefig(out, dpi=60)
