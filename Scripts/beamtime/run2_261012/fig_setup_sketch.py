"""Reference sketches of the plenoptic array setup for a presentation animation.

Writes setup_side.png (side view, not to scale, with real numbers as labels) and
setup_grid.png (the 21 x 21 detector grid and the 2 x 2 sample tiles).
usage: fig_setup_sketch.py <out dir>
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

# side view
fig, ax = plt.subplots(figsize=(13, 5.2))
ax.set_xlim(-0.5, 12.5); ax.set_ylim(-3.2, 3.2); ax.axis("off")
ax.add_patch(plt.Circle((0, 0), 0.18, color="#f2b600"))
ax.text(0, -0.55, "X-ray source\n110 kV, 7 um spot", ha="center", va="top", fontsize=11)
# cone towards three detector positions
det_x = 11.0
for yd, c in [(-2.4, "#9ecae1"), (0.0, "#3182bd"), (2.4, "#9ecae1")]:
    ax.add_patch(Polygon([[0, 0], [det_x, yd - 0.35], [det_x, yd + 0.35]], closed=True, color=c, alpha=0.35, lw=0))
    ax.add_patch(Rectangle((det_x, yd - 0.35), 0.18, 0.7, color="#444"))
ax.text(det_x + 0.35, 2.4, "detector moved\nto 21 x 21 positions,\n19 mm apart", va="center", fontsize=11)
ax.text(det_x + 0.35, 0.0, "Timepix3 detector\n256 x 256 px, 55 um", va="center", fontsize=11)
ax.annotate("", (det_x - 0.1, -2.9), (det_x - 0.1, 2.9), arrowprops=dict(arrowstyle="<->", color="#666"))
# sample cube close to the source
ax.add_patch(Rectangle((1.0, -0.3), 0.6, 0.6, fill=False, lw=2, color="k"))
for k in np.linspace(-0.22, 0.22, 6):
    ax.plot([1.02, 1.58], [k, k], color="#e6550d", lw=1.5)
ax.text(1.3, 0.55, "glass-fibre / resin cube\n~1 mm, fibres along the beam", ha="center", va="bottom", fontsize=11)
ax.annotate("", (1.3, -1.25), (0, -1.25), arrowprops=dict(arrowstyle="<->"))
ax.text(0.65, -1.4, "~49 mm", ha="center", va="top", fontsize=11)
ax.annotate("", (det_x, -3.05), (0, -3.05), arrowprops=dict(arrowstyle="<->"))
ax.text(det_x / 2, -2.95, "~1.12 m source to detector  ->  magnification 22.8, 2.4 um per pixel at the sample",
        ha="center", va="bottom", fontsize=11)
ax.text(5.5, 1.9, "each detector position = one view of the sample\nview angles up to +/- 9.6 deg (no sample rotation)",
        ha="center", fontsize=11, color="#08519c")
ax.set_title("Plenoptic (array) setup, side view, not to scale", fontsize=13)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "setup_side.png"), dpi=110); plt.close()

# detector grid and tiles
fig, ax = plt.subplots(1, 2, figsize=(12, 5.6))
g = np.arange(-10, 11) * 19
Y, Z = np.meshgrid(g, g)
ax[0].scatter(Y, Z, s=14, color="#3182bd")
ax[0].scatter([0], [0], s=60, color="#e6550d", zorder=3)
ax[0].set_aspect("equal"); ax[0].set_xlabel("detector y (mm)"); ax[0].set_ylabel("detector z (mm)")
ax[0].set_title("Detector positions: 21 x 21 = 441 views\n19 mm pitch, centre view in orange", fontsize=11)
s = 0.45
for (dy, dz), lab in zip([(-1, -1), (1, -1), (-1, 1), (1, 1)], ["T1", "T2", "T3", "T4"]):
    ax[1].add_patch(Rectangle((dy * s / 2 - 0.3, dz * s / 2 - 0.3), 0.6, 0.6, fill=False, lw=2,
                              color={"T1": "#e41a1c", "T2": "#377eb8", "T3": "#4daf4a", "T4": "#984ea3"}[lab]))
    ax[1].text(dy * s / 2 + dy * 0.18, dz * s / 2 + dz * 0.18, lab, ha="center", va="center", fontsize=12)
ax[1].add_patch(Rectangle((-0.55, -0.55), 1.1, 1.1, fill=False, lw=1, ls="--", color="k"))
ax[1].set_xlim(-0.8, 0.8); ax[1].set_ylim(-0.8, 0.8); ax[1].set_aspect("equal")
ax[1].set_xlabel("sample y (mm)"); ax[1].set_ylabel("sample z (mm)")
ax[1].set_title("2 x 2 tiles: field of view ~0.6 mm at the sample,\nsample shifted 0.45 mm between tiles to cover the ~1 mm cube",
                fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "setup_grid.png"), dpi=110); plt.close()
print("written", OUT)
