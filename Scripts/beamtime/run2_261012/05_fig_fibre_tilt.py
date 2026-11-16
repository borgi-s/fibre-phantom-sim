import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
D, A_DIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SDD = 1124.46
flat = np.load(os.path.join(D, "flats.npy"), mmap_mode="r")
bad = np.load(os.path.join(D, "badpix.npy"))
P = np.load(os.path.join(D, "proj_Proj_T1_e30.npy"), mmap_mode="r")
fd = json.load(open(os.path.join(A_DIR, "fibre_direction.json"), encoding="utf-8"))


def ab(iz, iy):
    a = -np.log((P[iz, iy].astype(float) / flat[iz, iy].astype(float).clip(1)).clip(1e-3))
    a[bad] = (ndi.gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(ndi.gaussian_filter((~bad).astype(np.float32), 1.5), 1e-6))[bad]  # fill from good neighbours (bad clusters up to 7 px)
    # display in lab orientation: horizontal = sample y, vertical = sample z (image axes: +y -> -row, +z -> -col)
    return a.T


ang = lambda k: np.degrees(np.arctan(19 * k / SDD))
fig = plt.figure(figsize=(18, 9))
views = [(10, 0, "view tilted 9.6 deg to -y"), (10, 10, "straight along the beam (centre)"), (12, 18, "view tilted ~8 deg to +y (along the fibres)")]
for i, (iz, iy, lab) in enumerate(views):
    ax = fig.add_subplot(2, 4, i + 1)
    ax.imshow(ab(iz, iy)[::-1, ::-1], cmap="gray", vmin=0.2, vmax=0.8, extent=[0, 617, 0, 617])
    ax.set_title(f"{lab}\n(view y {ang(iy - 10):+.1f} deg, z {ang(iz - 10):+.1f} deg)", fontsize=10)
    ax.set_xlabel("sample y (um)"); ax.set_ylabel("sample z (um)")
for t in (1, 2, 3, 4):
    coh = np.load(os.path.join(A_DIR, f"coherence_T{t}.npy"))[0]
    ax = fig.add_subplot(2, 4, 4 + t)
    e = ang(10.5)
    im = ax.imshow(coh, origin="lower", cmap="viridis", extent=[-e, e, -e, e], vmin=0, vmax=0.8)
    ky, kz = fd[str(t)]["fit_k"]
    ax.plot(ang(ky), ang(kz), "r+", ms=16, mew=2)
    ax.plot(0, 0, "wx", ms=8)
    ax.set_title(f"Tile {t}: streakiness per view\nfibres point at y {fd[str(t)]['tilt_y_deg']:+.1f}, z {fd[str(t)]['tilt_z_deg']:+.1f} deg", fontsize=10)
    ax.set_xlabel("view angle in y (deg)"); ax.set_ylabel("view angle in z (deg)")
plt.colorbar(im, ax=ax, fraction=0.046)
ax = fig.add_subplot(2, 4, 4)
ax.axis("off")
ax.text(0, 0.95, "How to read this", fontsize=13, weight="bold", va="top")
ax.text(0, 0.82, "- Each of the 441 detector positions looks through\n  the cube at a slightly different angle (up to 9.6 deg).\n"
        "- Fibres along the viewing direction look like dots;\n  fibres at an angle look like streaks.\n"
        "- Bottom row: how streaky each view is (dark = dots).\n  White x = straight along the beam.\n  Red + = direction the fibres actually point.\n"
        "- The fibres point about 8-10 deg sideways (y),\n  close to the edge of the 9.6 deg view range.", fontsize=10.5, va="top")
plt.tight_layout(); plt.savefig(OUT, dpi=80)
