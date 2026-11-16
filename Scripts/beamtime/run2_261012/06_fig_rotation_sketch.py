import sys, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Arc
from scipy import ndimage as ndi
D, OUT = sys.argv[1], sys.argv[2]
TILT = 8.0

# ---------- sketch ----------
fig = plt.figure(figsize=(17, 7.5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.set_title("Lab axes (motor directions)", fontsize=13)
L = 1.0
for v, lab, col in (((1, 0, 0), "+x (along beam: xs, xd)", "tab:blue"), ((0, 1, 0), "+y (ys, yd)", "tab:green"), ((0, 0, 1), "+z (zs, zd, up)", "tab:purple")):
    ax.quiver(0, 0, 0, *[1.6 * c for c in v], color=col, lw=3, arrow_length_ratio=0.12)
    ax.text(*[1.75 * c for c in v], lab, color=col, fontsize=11)
ax.scatter([-1.5], [0], [0], s=150, c="gold", edgecolors="k"); ax.text(-1.5, 0, 0.18, "source", fontsize=10)
ax.plot([-1.5, 2.2], [0, 0], [0, 0], "--", c="deepskyblue", lw=1.5)
yy, zz = np.meshgrid([-0.7, 0.7], [-0.7, 0.7])
ax.plot_surface(np.full_like(yy, 2.2), yy, zz, color="grey", alpha=0.3); ax.text(2.2, 0.75, 0.75, "detector", fontsize=10)
# cube with tilted fibres
c = 0.3
for a in (-c, c):
    for b in (-c, c):
        ax.plot([-c, c], [a, a], [b, b], "k-", lw=1); ax.plot([a, a], [-c, c], [b, b], "k-", lw=1); ax.plot([a, a], [b, b], [-c, c], "k-", lw=1)
t = np.tan(np.radians(TILT)) * 3  # exaggerated x3 for visibility
for y0 in np.linspace(-0.2, 0.2, 4):
    for z0 in np.linspace(-0.2, 0.2, 3):
        ax.plot([-c, c], [y0 - t * c, y0 + t * c], [z0, z0], c="orange", lw=1.5)
ax.text(0, -0.9, -0.55, "cube, fibres in orange\n(tilt drawn 3x larger)", fontsize=9)
ax.set_xlim(-1.6, 2.4); ax.set_ylim(-1.2, 1.2); ax.set_zlim(-1, 1)
ax.view_init(elev=22, azim=-60); ax.set_axis_off()

ax = fig.add_subplot(1, 2, 2)
ax.set_title("Seen from above: what to rotate", fontsize=13)
ax.annotate("", xy=(4.3, 0), xytext=(-4.3, 0), arrowprops=dict(arrowstyle="->", color="deepskyblue", lw=2))
ax.text(-4.3, 0.15, "beam (+x) ->", color="deepskyblue", fontsize=11)
ax.annotate("", xy=(-4.0, 2.6), xytext=(-4.0, 1.4), arrowprops=dict(arrowstyle="->", color="tab:green", lw=2.5))
ax.text(-3.85, 2.0, "+y (ys motor)", color="tab:green", fontsize=11)
s = 1.6
sq = np.array([[-s, -s], [s, -s], [s, s], [-s, s]])
ax.add_patch(Polygon(sq, closed=True, fill=False, lw=2))
ang = np.radians(TILT)
for y0 in np.linspace(-1.2, 1.2, 7):
    x = np.array([-s, s]); y = y0 + np.tan(ang) * x
    ax.plot(x, y, c="orange", lw=2)
ax.plot([0, 3.2], [0, 3.2 * np.tan(ang)], c="red", lw=2.5)
ax.text(3.25, 3.2 * np.tan(ang) + 0.05, f"fibre direction\n~{TILT:.0f} deg towards +y", color="red", fontsize=11)
ax.add_patch(Arc((0, 0), 5.0, 5.0, theta1=0, theta2=TILT, color="red", lw=1.5))
arr = FancyArrowPatch((2.0, 2.65), (2.75, 1.75), connectionstyle="arc3,rad=-0.35", arrowstyle="-|>", mutation_scale=22, lw=2.5, color="black")
ax.add_patch(arr)
ax.text(1.0, 3.0, f"rotate ~{TILT:.0f} deg about the vertical (z) axis\nso the downstream end of the fibres\nmoves towards -y", fontsize=11.5, weight="bold")
ax.text(-4.3, -3.6, "Tilt drawn to scale (8 deg). Measured 7.5 / 6.5 / 8.1 / 9.4 deg in the 4 tiles.\n"
        "Small extra tilt in z (+1 to +2.5 deg, upwards downstream) is negligible.\n"
        "Drawn with +ys up on the page: if +ys points to your LEFT when you look along the beam,\n"
        "this is the view from above; if +ys points RIGHT, it is the view from below.",
        fontsize=9.5, va="top")
ax.set_xlim(-4.6, 6.2); ax.set_ylim(-4.6, 3.8); ax.set_aspect("equal"); ax.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "rotation_sketch.png"), dpi=90)

# ---------- what dots look like ----------
flat = np.load(os.path.join(D, "flats.npy"), mmap_mode="r")
bad = np.load(os.path.join(D, "badpix.npy"))


def ab(t, e, iz, iy):
    P = np.load(os.path.join(D, f"proj_Proj_T{t}_e{e:02d}.npy"), mmap_mode="r")
    a = P[iz, iy].astype(float) / (flat[iz, iy].astype(float) * e / 30).clip(0.1)
    a[bad] = (ndi.gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(ndi.gaussian_filter((~bad).astype(np.float32), 1.5), 1e-6))[bad]  # fill from good neighbours (bad clusters up to 7 px)
    return a


fig, axs = plt.subplots(2, 3, figsize=(16, 11))
cases = [(1, 10, 10, "NOW at detector 0,0 (straight along beam):\nstreaks = fibres tilted"),
         (1, 11, 18, "detector yd +152, zd +19 (view ~7.7 deg to +y):\nround dots = looking along the fibres"),
         (3, 11, 18, "same view, tile 3 (other part of the cube):\nround dots")]
for k, (t, iz, iy, lab) in enumerate(cases):
    for r, e in enumerate((30, 5)):
        a = ab(t, e, iz, iy)
        lo, hi = np.percentile(a, [2, 99])
        axs[r, k].imshow(a, cmap="gray", vmin=lo, vmax=hi)
        axs[r, k].set_title(f"{lab}\n{e} s exposure", fontsize=10.5)
        axs[r, k].set_xticks([]); axs[r, k].set_yticks([])
fig.suptitle("What to look for: after the right rotation, the detector 0,0 image should look like the middle/right panels "
             "(dots ~6 px = 15 um across).\nRaw detector frame, divided by flat, no other processing. Dark = more absorption. "
             "Image orientation does not matter for dots vs streaks.", fontsize=11, y=0.995)
plt.tight_layout(rect=(0, 0, 1, 0.94)); plt.savefig(os.path.join(OUT, "what_dots_look_like.png"), dpi=80)
