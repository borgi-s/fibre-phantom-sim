"""Diagnostic figure for one run-3 recon: residual maps, masks, pass-1 mean, slices, g fit by L."""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, run = sys.argv[1], sys.argv[2]
d = os.path.join(R, run)
s = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
sl = np.load(os.path.join(d, "slices.npz"))
rs = np.load(os.path.join(d, "resid.npz"))
m1 = np.load(os.path.join(d, "pass1_mean.npy"))
mk = np.load(os.path.join(d, "mask_pass2.npy"))
fig, ax = plt.subplots(3, 4, figsize=(17, 13))


def show(a, img, t, p=(1, 99), cmap="gray"):
    lo, hi = np.percentile(img, p)
    im = a.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
    a.set_title(t, fontsize=9)
    plt.colorbar(im, ax=a, fraction=0.046)


show(ax[0, 0], rs["r_central"], "data residual r = (b - g(L_out))/dref, central view")
show(ax[0, 1], rs["central"], "final residual, central view", cmap="RdBu_r")
show(ax[0, 2], rs["corner"], "final residual, corner view (iz0, iy0)", cmap="RdBu_r")
ax[0, 3].imshow(rs["rms_view"].reshape(21, 21), cmap="viridis")
ax[0, 3].set_title("rms residual per view [iz, iy]", fontsize=9)
show(ax[1, 0], m1, "pass-1 depth mean")
ax[1, 1].imshow(mk, cmap="gray")
ax[1, 1].set_title(f"pass-2 mask, area {s['mask_area_mm2']['pass1']:.3f} mm2", fontsize=9)
show(ax[1, 2], sl["mean_core"], "pass-2 depth mean")
zs = sl["zs"]
show(ax[1, 3], sl[f"xy_{zs[2]}"], f"xy slice, depth {sl['depth_mm'][2]:.3f} mm")
show(ax[2, 0], sl[f"xy_{zs[0]}"], f"xy slice, depth {sl['depth_mm'][0]:.3f} mm")
show(ax[2, 1], sl["xz_mid"], "beam (vertical) x lab z, mid y")
ax[2, 1].set_aspect("auto")
show(ax[2, 2], sl["yz_mid"], "beam (vertical) x lab y, mid z")
ax[2, 2].set_aspect("auto")
g = s["g_pass2"]
bins = np.array(g["resid_by_L"])
ax[2, 3].errorbar(0.5 * (bins[:, 0] + bins[:, 1]), bins[:, 3], yerr=bins[:, 4], fmt="o")
ax[2, 3].axhline(0, color="k", lw=0.5)
ax[2, 3].set_xlabel("L_tot (mm)")
ax[2, 3].set_ylabel("fit residual g(L) - b (mean +- std)")
ax[2, 3].set_title(f"g fit: w {np.round(g['w'], 3)} mu {np.round(g['mu'], 3)}", fontsize=9)
fig.suptitle(f"{run}: pass2 {s['pass2']['stop']} it {s['pass2']['it']}, rms resid {s['pass2']['rms_resid']:.3f}")
fig.tight_layout()
fig.savefig(os.path.join(R, f"diag_{run}.png"), dpi=70)
print("saved")
