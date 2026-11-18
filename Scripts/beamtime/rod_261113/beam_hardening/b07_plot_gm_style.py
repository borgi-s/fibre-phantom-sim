"""Beam-hardening figure in the style of Figures/group_meeting_2026-11-16/beam_hardening/fig_beam_hardening.png,
updated with the run-3 measurement (pooled over V0..V3, 441 views) and the b05/b06 sensor models
(12 keV threshold, charge sharing sigma 8 um, W K lines, 110 kV, s = 1).

Curves: Si 300 um and CdTe 1 mm narrow-beam models (line Al 0.5 mm, band Al 0 to 1 mm, no anode filtration),
Si 300 um + open-beam floor (best fit of b06: Al 0.76 mm, W 2.1 um, floor 6.8 %), one mu (least squares on the
measured bins), measured run 3 (side-wall-exit rays, 0.25 mm bins; end-face-exit rays near 30 mm) and the two
2026-11-12 points (M 22.8).
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bh_spec as M  # noqa: E402

OUT = os.path.join(os.environ.get("ROD261113_ROOT", os.getcwd()), "beam_hardening")
D = dict(np.load(os.path.join(OUT, "red", "pooled.npz")))
ok = D["Ns"] > 2000
Ld, ad = D["Ls"][ok], D["as_"][ok]
okE = (D["Ne"] > 2000) & (D["Le"] > 29.0)
LdE, adE = D["Le"][okE], D["ae"][okE]
fl = json.load(open(os.path.join(OUT, "floor_tests.json"), encoding="utf-8"))["floor_fits"]["Si_open_s1"]

L = np.linspace(0, 35, 281)
HE = {k: M.sensor_hits(k, sigma_um=8.0)[0] for k in ("Si", "CdTe")}


def T_model(kind, tAl, tW=0.0, b=0.0):
    w = M.source(tW, 0.06) * M.filters(tAl) * HE[kind]
    return (1 - b) * M.T_of_L(w, L) + b


Lall = np.concatenate([Ld, LdE])
aall = np.concatenate([ad, adE])
mu1 = float(np.sum(Lall * aall) / np.sum(Lall * Lall))  # one mu through the origin
print("one mu", round(mu1, 4), "/mm; Si+floor", {k: fl[k] for k in ("tAl_mm", "tW_um", "b", "rms_side")})
for kind in ("Si", "CdTe"):
    print(kind, "Al 0.5: T(6) %.3f T(30) %.4f" % tuple(np.interp([6, 30], L, T_model(kind, 0.5))))

plt.rcParams.update({"font.family": "Arial", "font.size": 20})
fig, ax = plt.subplots(figsize=(9, 7), dpi=200)
ax.fill_between(L, T_model("Si", 0.0), T_model("Si", 1.0), color="#2C6AA8", alpha=0.25, lw=0)
ax.plot(L, T_model("Si", 0.5), color="#2C6AA8", lw=2.5, label="Model, Si 300 µm")
ax.fill_between(L, T_model("CdTe", 0.0), T_model("CdTe", 1.0), color="#A8540F", alpha=0.25, lw=0)
ax.plot(L, T_model("CdTe", 0.5), color="#A8540F", lw=2.5, label="Model, CdTe 1 mm")
ax.plot(L, T_model("Si", fl["tAl_mm"], fl["tW_um"], fl["b"]), color="#2C6AA8", lw=2.5, ls="-.",
        label=f"Si 300 µm + {100 * fl['b']:.1f} % floor")
ax.plot(L, np.exp(-mu1 * L), color="#555555", lw=2, ls="--", label=f"One μ ({mu1:.2f} /mm)")
ax.plot(Ld, np.exp(-ad), "o", ms=4, color="#990000", zorder=5, label="Measured, run 3")
ax.plot(LdE, np.exp(-adE), "s", ms=7, color="#990000", zorder=5)
ax.errorbar([4.0], [0.26], xerr=[[0.0], [2.3]], fmt="o", ms=12, mfc="white", mec="#990000", color="#990000",
            capsize=6, lw=2, zorder=5, label="Measured, 11-12")
ax.plot([30.0], [0.089], "o", ms=12, mfc="white", mec="#990000", mew=2, zorder=5)
ax.set_yscale("log")
ax.set_xlim(0, 35)
ax.set_ylim(1e-3, 1.2)
ax.set_xlabel("Path length in rod (mm)")
ax.set_ylabel("Transmission T")
ax.legend(frameon=False, fontsize=16, loc="lower left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
out = os.path.join(OUT, "figs", "fig_beam_hardening_run3.png")
fig.savefig(out, dpi=200)
print(out)
