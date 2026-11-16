"""Slide figure (1/3 of a 16:9 slide): M(xs) fit on top, implied minus motor xs below."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import OUT, PIX

T = {t["idx"]: t for t in json.load(open(os.path.join(OUT, "tips.json"), encoding="utf-8")) if t["found"]}
F = json.load(open(os.path.join(OUT, "final.json"), encoding="utf-8"))
SDD, X0, COV = F["SDD"], F["X0"], np.array(F["cov"])
pairs = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17)]
xs_p = np.array([T[a]["xs"] for a, b in pairs])
# original (2026-05) detector sign convention, whose pinhole fit gives SDD ~ 1171.6 mm
M_p = np.array([(T[b]["yd"] - T[a]["yd"] - (T[b]["v_tip"] - T[a]["v_tip"]) * PIX) / (T[b]["ys"] - T[a]["ys"])
                for a, b in pairs])
from scipy.optimize import least_squares
SDD, X0 = least_squares(lambda p: (p[0] / (xs_p - p[1]) - M_p) / M_p, [1171.6, 1.3]).x
print(f"fit: SDD = {SDD:.2f} mm, x_src = {X0:+.2f} mm")
SCANS = [  # key, motor xs, measured M
    ("260703", np.array([130.0]), np.array([np.mean([8.5550, 8.5540, 8.5616, 8.5563])])),
    ("250905", np.array([130.0, 130.5, 131.0, 131.5]), np.array([8.6283, 8.6049, 8.5775, 8.5497])),
    ("261008", np.array([49.0]), np.array([22.86])),
]
x_impl = lambda M: X0 + SDD / M

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
C = {"pin": "#2a78d6", "260703": "#eb6834", "250905": "#1baf7a", "261008": "#6250d6"}
MK = {"pin": "o", "260703": "s", "250905": "^", "261008": "D"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.default": "regular",
})

fig, (a, b) = plt.subplots(2, 1, figsize=(4.3, 5.4), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 1.15], hspace=0.08))
XD = 1148.0  # detector motor label (poslog), source assumed at xs = 0
LAB = "#eb6834"
xx = np.linspace(50, 500, 600)
a.plot(xx, XD / xx, color=LAB, lw=1.6, ls=(0, (4, 2)), zorder=2)
a.plot(xx, SDD / (xx - X0), color=INK, lw=1.6, zorder=3)
a.plot(xs_p, M_p, MK["pin"], ms=7, mfc=C["pin"], mec="white", mew=0.8, zorder=5)
a.text(0.97, 0.95, "fit", transform=a.transAxes, ha="right", va="top", color=INK)
a.text(0.97, 0.87, "motor labels", transform=a.transAxes, ha="right", va="top", color=LAB)
a.set_yscale("log")
a.set_yticks([3, 5, 10, 20])
a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a.set_ylim(2.1, 28)
a.set_ylabel("M")

b.axhline(0, color=INK2, lw=0.8)
err = lambda Mmod: (Mmod / M_p - 1) * 100
b.plot(xx, (XD / xx) / (SDD / (xx - X0)) * 100 - 100, color=LAB, lw=1.6, ls=(0, (4, 2)), zorder=4)
b.plot(xs_p, err(XD / xs_p), MK["pin"], ms=6, mfc=LAB, mec="white", mew=0.8, zorder=6)
b.plot(xs_p, err(SDD / (xs_p - X0)), MK["pin"], ms=6, mfc=INK, mec="white", mew=0.8, zorder=7)
print("label M error (%):", np.round(err(XD / xs_p), 2))
print("fit M error (%):", np.round(err(SDD / (xs_p - X0)), 3))
print("label M error at xs 50 (%):", round((XD / 50) / (SDD / (50 - X0)) * 100 - 100, 2))
b.set_ylim(-5.0, 0.6)
b.set_yticks([-4, -2, 0])
b.set_ylabel("$\\Delta M/M$ (%)")
b.set_xlabel("$x_s$ (mm)")
b.set_xlim(40, 510)

for ax in (a, b):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)

fig.align_ylabels((a, b))
for ext in ("pdf", "svg", "png"):
    fp = os.path.join(OUT, f"fig_M_slide_pin.{ext}")
    fig.savefig(fp, dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=(ext != "png"))
    print(fp)
