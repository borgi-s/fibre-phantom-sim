"""Visual check of the view-index to image-axis pairing (normal: ky->rows; swap: ky->cols), V0."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

sys.argv = [sys.argv[0], sys.argv[1]]
OUT = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "s04_refocus.py"), encoding="utf-8").read()
src = src.split("if len(sys.argv) > 2")[0]  # definitions only
exec(compile(src, "s04_refocus_defs", "exec"))

A = line_integrals("V0")
ds = [-3.0, -1.0, 0.0, 1.0, 3.0]
fig, ax = plt.subplots(2, 5, figsize=(20, 8.4))
for i, sw in enumerate((False, True)):
    st = refocus(A, ds, swap=sw)
    for j, d in enumerate(ds):
        h = st[j] - ndi.gaussian_filter(st[j], 4)
        v = np.percentile(np.abs(h[40:216, 40:216]), 99)
        ax[i, j].imshow(h[60:196, 60:196], cmap="gray", vmin=-v, vmax=v)
        ax[i, j].set_title(f"{'swap' if sw else 'normal'} d={d} mm (high-pass)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig00_pairing_check.png"), dpi=90)
