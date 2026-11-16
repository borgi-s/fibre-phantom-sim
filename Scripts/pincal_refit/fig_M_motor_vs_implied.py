"""Publication figure: pin-calibration magnification fit M(xs) = SDD / (xs - x_src),
with every independent M measurement drawn at its MOTOR xs and arrowed to the xs the
fit implies for that M (x_impl = x_src + SDD / M_meas).

Inputs: tips.json, final.json (from final.py, adopted sign +row = +y).
Outputs: fig_M_motor_vs_implied.{pdf,svg,png} next to this script.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
from common import OUT, PIX

# ---------------------------------------------------------------- data
T = {t["idx"]: t for t in json.load(open(os.path.join(OUT, "tips.json"), encoding="utf-8")) if t["found"]}
F = json.load(open(os.path.join(OUT, "final.json"), encoding="utf-8"))
SDD, X0, COV = F["SDD"], F["X0"], np.array(F["cov"])
SIG_V = 0.10
pairs = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17)]
xs_p, M_p, eM_p = [], [], []
for a, b in pairs:
    A, B = T[a], T[b]
    d = B["ys"] - A["ys"]
    xs_p.append(A["xs"])
    M_p.append((B["yd"] - A["yd"] + (B["v_tip"] - A["v_tip"]) * PIX) / d)
    eM_p.append(np.sqrt(A["ev_tip"] ** 2 + B["ev_tip"] ** 2 + 2 * SIG_V ** 2) * PIX / d)
xs_p, M_p, eM_p = map(np.array, (xs_p, M_p, eM_p))

# independent scan measurements (motor xs, measured M, 1 sigma on M)
m260703 = np.array([8.5550, 8.5540, 8.5616, 8.5563])  # centroid-drift fits, xs = 130 grid
SCANS = [
    dict(key="261008", label="261008 beamtime run 1 (tile registration)",
         xs=np.array([49.0]), M=np.array([22.86]),
         eM=np.array([22.86 / 187.0])),  # +-1 px on the 187 px tile shift
    dict(key="260703", label="260703 scan (centroid drift)",
         xs=np.array([130.0]), M=np.array([m260703.mean()]),
         eM=np.array([m260703.std(ddof=1)])),
    dict(key="250905", label="250905 scan (registration)",
         xs=np.array([130.0, 130.5, 131.0, 131.5]), M=np.array([8.6283, 8.6049, 8.5775, 8.5497]),
         eM=None),
]


def Mfit(x):
    return SDD / (x - X0)


def sigM(x):
    g = np.stack([1 / (x - X0), SDD / (x - X0) ** 2])
    return np.sqrt(np.einsum("i...,ij,j...->...", g, COV, g))


def x_impl(M, eM=None):
    x = X0 + SDD / M
    g = np.array([1 / M, 1.0])
    e_fit = np.sqrt(g @ COV @ g)
    e_meas = 0.0 if eM is None else SDD / M ** 2 * eM
    return x, np.sqrt(e_fit ** 2 + e_meas ** 2)


for s in SCANS:
    xi, ei = zip(*[x_impl(m, None if s["eM"] is None else e) for m, e in
                   zip(s["M"], s["eM"] if s["eM"] is not None else [None] * len(s["M"]))])
    s["xi"], s["exi"] = np.array(xi), np.array(ei)
    s["dx"] = s["xi"] - s["xs"]
    print(f'{s["key"]}: motor {s["xs"]} -> implied {np.round(s["xi"], 3)} '
          f'(dx {np.round(s["dx"], 3)} +- {np.round(s["exi"], 3)} mm)')
xi_p = X0 + SDD / M_p
exi_p = SDD / M_p ** 2 * eM_p
print("pin pairs dx (mm):", np.round(xi_p - xs_p, 3))

# ---------------------------------------------------------------- style
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
C = {"pin": "#2a78d6", "261008": "#6250d6", "260703": "#eb6834", "250905": "#1baf7a"}
MK = {"pin": "o", "261008": "D", "260703": "s", "250905": "^"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    "savefig.dpi": 600, "mathtext.default": "regular",
})


def grid(ax):
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def panel_tag(ax, t):
    ax.text(-0.02, 1.02, t, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom", color=INK)


fig = plt.figure(figsize=(7.2, 4.9))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.35, 1], height_ratios=[1.55, 1],
              hspace=0.42, wspace=0.30, left=0.08, right=0.985, top=0.90, bottom=0.10)
gsr = gs[:, 1].subgridspec(2, 1, hspace=0.42)
axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[1, 0], sharex=axA)
axC = fig.add_subplot(gsr[0])
axD = fig.add_subplot(gsr[1])

# ---------------------------------------------------------------- (a) full fit
xx = np.linspace(40, 900, 800)
axA.plot(xx, Mfit(xx), color=INK, lw=1.3, zorder=3,
         label=rf"fit $M = SDD/(x_s - x_{{src}})$")
axA.errorbar(xs_p, M_p, yerr=eM_p, fmt=MK["pin"], ms=4.5, mfc=C["pin"], mec="white", mew=0.7,
             ecolor=C["pin"], elinewidth=0.8, zorder=5, label="pin pairs (260507, calibration)")
for s in SCANS:
    axA.plot(s["xs"], s["M"], MK[s["key"]], ms=5, mfc="white", mec=C[s["key"]], mew=1.2,
             zorder=6, label=s["label"])
axA.set_yscale("log")
axA.set_yticks([1.5, 2, 3, 5, 8, 10, 15, 20, 25])
axA.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
axA.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axA.set_ylim(1.25, 30)
axA.set_ylabel("magnification M")
for (lo, hi) in [(44.5, 51.5), (127, 134)]:
    axA.axvspan(lo, hi, color=INK2, alpha=0.10, lw=0, zorder=1)
axA.text(48, 1.38, "c", ha="center", fontsize=7, color=INK2, fontweight="bold")
axA.text(130.5, 1.38, "d", ha="center", fontsize=7, color=INK2, fontweight="bold")
axA.text(0.97, 0.95,
         f"SDD = {SDD:.2f} $\\pm$ {np.sqrt(COV[0, 0]):.2f} mm\n"
         f"$x_{{src}}$ = {X0:.2f} $\\pm$ {np.sqrt(COV[1, 1]):.2f} mm",
         transform=axA.transAxes, ha="right", va="top", fontsize=7, color=INK,
         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, lw=0.6))
plt.setp(axA.get_xticklabels(), visible=False)
grid(axA)
panel_tag(axA, "a")

# ---------------------------------------------------------------- (b) implied minus motor
axB.axhline(0, color=INK2, lw=0.7, zorder=2)
axB.errorbar(xs_p, xi_p - xs_p, yerr=exi_p, fmt=MK["pin"], ms=4.5, mfc=C["pin"], mec="white",
             mew=0.7, ecolor=C["pin"], elinewidth=0.8, zorder=7)
for s in SCANS:
    axB.errorbar(s["xs"], s["dx"], yerr=s["exi"], fmt=MK[s["key"]], ms=5, mfc=C[s["key"]],
                 mec="white", mew=0.7, ecolor=C[s["key"]], elinewidth=0.8, zorder=6)
axB.set_xlim(0, 880)
axB.set_ylim(-1.75, 0.55)
axB.set_xlabel("sample motor position $x_s$ (mm)")
axB.set_ylabel("$x_{impl} - x_{motor}$ (mm)")
grid(axB)
panel_tag(axB, "b")


# ---------------------------------------------------------------- (c), (d) zooms
def zoom(ax, xlo, xhi, keys, ylo, yhi, tag, title):
    xz = np.linspace(xlo, xhi, 300)
    ax.fill_between(xz, Mfit(xz) - sigM(xz), Mfit(xz) + sigM(xz), color=INK2, alpha=0.18, lw=0)
    ax.plot(xz, Mfit(xz), color=INK, lw=1.3, zorder=3)
    for s in SCANS:
        if s["key"] not in keys:
            continue
        c = C[s["key"]]
        for x, m, xi, exi, dx in zip(s["xs"], s["M"], s["xi"], s["exi"], s["dx"]):
            ax.add_patch(FancyArrowPatch((x, m), (xi, m), arrowstyle="-|>", mutation_scale=7,
                                         color=c, lw=0.9, shrinkA=3.5, shrinkB=3.5, zorder=4))
            ax.errorbar([xi], [m], xerr=[exi], fmt=MK[s["key"]], ms=5, mfc=c, mec="white",
                        mew=0.7, ecolor=c, elinewidth=0.8, capsize=0, zorder=6)
            ax.plot([x], [m], MK[s["key"]], ms=5, mfc="white", mec=c, mew=1.2, zorder=6)
        if len(s["xs"]) == 1:
            dx, exi = s["dx"][0], s["exi"][0]
            txt = f"{s['key']}: $\\Delta$ = {dx:+.2f} $\\pm$ {exi:.2f} mm"
        else:
            txt = f"{s['key']}: $\\Delta$ = {s['dx'].min():+.2f} to {s['dx'].max():+.2f} mm"
        ax.text(*LABEL_POS[s["key"]], txt, transform=ax.transAxes, fontsize=6.8, color=c,
                ha="right", va="top")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_ylabel("M")
    ax.set_title(title, loc="left", color=INK2, fontsize=7.2, pad=3)
    grid(ax)
    panel_tag(ax, tag)


LABEL_POS = {"261008": (0.97, 0.95), "260703": (0.97, 0.95), "250905": (0.97, 0.86)}
zoom(axC, 44.5, 51.5, ["261008"], 21.1, 24.4, "c", "beamtime 261008, commanded M 22.8")
zoom(axD, 127, 134, ["260703", "250905"], 8.36, 8.72, "d", "260703 and 250905 scans")
axD.set_xlabel("sample motor position $x_s$ (mm)")

# marker-key legend: hollow = motor, filled = implied
from matplotlib.lines import Line2D
h, l = axA.get_legend_handles_labels()
order = [0, 4, 2, 3, 1]  # fit, pin, 260703, 250905, 261008
h, l = [h[i] for i in order], [l[i] for i in order]
h += [Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=INK2, mew=1.2),
      Line2D([], [], ls="none", marker="o", ms=5, mfc=INK2, mec="white", mew=0.7)]
l += ["measured M at motor $x_s$", "same M at fit-implied $x_s$"]
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.53, 1.0),
           handlelength=1.6, columnspacing=1.2, handletextpad=0.5)

for ext in ("pdf", "svg", "png"):
    fp = os.path.join(OUT, f"fig_M_motor_vs_implied.{ext}")
    fig.savefig(fp, dpi=600 if ext == "png" else None)
    print(fp, f"{os.path.getsize(fp) / 1e6:.2f} MB")
