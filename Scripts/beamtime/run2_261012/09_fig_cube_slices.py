import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
S, OUT = sys.argv[1], sys.argv[2]
mos = np.load(os.path.join(S, "mosaic_e30.npy"))
meta = json.load(open(os.path.join(S, "stack_meta.json"), encoding="utf-8"))
dep = np.array(meta["depth_um"])
inside = ndi.gaussian_filter(mos.mean(0), 6) > 0.3
sh = [((ndi.gaussian_filter(s, 1.2) - ndi.gaussian_filter(s, 6))[inside]).var() for s in mos]
fig, ax = plt.subplots(2, 4, figsize=(22, 11))
ax[0, 0].plot(dep, sh, "o-"); ax[0, 0].set_xlabel("position along beam (um, + = towards detector)"); ax[0, 0].set_title("how much fibre detail per slice\n(plateau = inside the cube, ~1.0 mm; spike at 0 = detector pattern)")
for a, j in zip(ax.ravel()[1:], [4, 12, 18, 24, 30, 36, 44]):
    s = mos[j]; lo, hi = np.percentile(s[inside], [1, 99])
    a.imshow(s, cmap="gray", vmin=lo, vmax=hi); a.set_title(f"slice at {dep[j]:+.0f} um along the beam" + (" (outside cube)" if abs(dep[j]) > 650 else ""))
fig.suptitle("Whole cube, 4 tiles stitched, 30 s per view, simple shift-and-add (no reconstruction). Bright = glass fibre. Width shown = 1.08 mm, 2.4 um per pixel", fontsize=14); plt.tight_layout(rect=(0,0,1,0.95)); plt.savefig(os.path.join(OUT, "stack_inspect.png"), dpi=60)
