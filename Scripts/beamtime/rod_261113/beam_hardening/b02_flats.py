"""Flat field across the 21 x 21 grid: intensity vs geometry, angular emission profile, and the mean-ToT-per-hit
(energy proxy) map.

Source fixed in the lab; the detector translates (zd, yd = 19 k mm) in its own plane (normal along the beam),
so the pure geometry factor per pixel is cos(theta) / r^2 (solid angle of a pixel seen from the source).
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bh_geom as G  # noqa: E402

ROOT = os.environ.get("ROD261113_ROOT", os.getcwd())
NPY = os.path.join(ROOT, "npy")
OUT = os.path.join(ROOT, "beam_hardening")
ITOT = os.path.join(OUT, "npy_tmp")
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)

F = np.load(os.path.join(NPY, "flats.npy")).astype(np.float64)
FT = np.load(os.path.join(ITOT, "flats_itot.npy")).astype(np.float64)
bad = np.load(os.path.join(NPY, "badpix.npy"))
good = ~bad
good[:3] = good[-3:] = False
good[:, :3] = good[:, -3:] = False
meta = json.load(open(os.path.join(NPY, "meta.json"), encoding="utf-8"))
tflat = np.zeros((21, 21))
for r in meta:
    if r.get("kind") == "flats":
        tflat[r["iz"], r["iy"]] = r["start_time"]
tflat = (tflat - tflat.min()) / 3600.0

M = np.array([[F[iz, iy][good].mean() for iy in range(21)] for iz in range(21)])
H = np.array([[FT[iz, iy][good].sum() / F[iz, iy][good].sum() for iy in range(21)] for iz in range(21)])

# geometry factor (source at lab origin, detector plane at SDD), mean over good pixels
Gm = np.zeros((21, 21))
thz = np.zeros((21, 21))
thy = np.zeros((21, 21))
jj = (np.arange(256) - 127.5) * G.PX
for iz in range(21):
    for iy in range(21):
        zd, yd = 19.0 * (iz - 10), 19.0 * (iy - 10)
        X = zd + jj[None, :]
        Y = yd + jj[:, None]
        r2 = X ** 2 + Y ** 2 + G.SDD ** 2
        g = (G.SDD / np.sqrt(r2)) / r2
        Gm[iz, iy] = g[good].mean()
        thz[iz, iy] = np.degrees(np.arctan(zd / G.SDD))
        thy[iz, iy] = np.degrees(np.arctan(yd / G.SDD))
Gm /= Gm[10, 10]
E = M / Gm
E /= E[10, 10]

# fit ln E (angular emission) and ln H with linear + quadratic terms in the emission angles
A = np.stack([np.ones(441), thz.ravel(), thy.ravel(), thz.ravel() ** 2, thy.ravel() ** 2,
              (thz * thy).ravel()], 1)
names = ["c", "z", "y", "zz", "yy", "zy"]
cE, *_ = np.linalg.lstsq(A, np.log(E).ravel(), rcond=None)
cH, *_ = np.linalg.lstsq(A, np.log(H).ravel(), rcond=None)
resE = np.log(E).ravel() - A @ cE
resH = np.log(H).ravel() - A @ cH
# time as an extra regressor (flat grid ran row by row, 9.5 h)
At = np.concatenate([A, tflat.ravel()[:, None]], 1)
cEt, *_ = np.linalg.lstsq(At, np.log(E).ravel(), rcond=None)
# correlation of the energy proxy with flux after removing the symmetric (even) parts
odd = lambda c: c[1] * thz.ravel() + c[2] * thy.ravel()  # noqa: E731
out = {
    "flat_mean_counts": {"min": float(M.min()), "max": float(M.max()), "row_iz0": float(M[0].mean()),
                         "row_iz20": float(M[20].mean()), "col_iy0": float(M[:, 0].mean()),
                         "col_iy20": float(M[:, 20].mean()), "centre": float(M[10, 10])},
    "geometry_factor": {"min": float(Gm.min()), "edge_z": float(Gm[0, 10]), "corner": float(Gm[0, 0])},
    "emission_fit_lnE_per_deg": dict(zip(names, map(float, cE))),
    "emission_fit_with_time": dict(zip(names + ["t_per_h"], map(float, cEt))),
    "emission_resid_rms": float(resE.std()),
    "E_ratio_z+_vs_z-": float(E[20, 10] / E[0, 10]), "E_ratio_y+_vs_y-": float(E[10, 20] / E[10, 0]),
    "tot_per_hit": {"min": float(H.min()), "max": float(H.max()), "centre": float(H[10, 10]),
                    "row_iz0": float(H[0].mean()), "row_iz20": float(H[20].mean()),
                    "col_iy0": float(H[:, 0].mean()), "col_iy20": float(H[:, 20].mean())},
    "lnH_fit_per_deg": dict(zip(names, map(float, cH))),
    "lnH_resid_rms": float(resH.std()),
    "dlnH_dlnE_odd_z": float(cH[1] / cE[1]), "dlnH_dlnE_odd_y": float(cH[2] / cE[2]),
    "corr_lnH_lnE_all": float(np.corrcoef(np.log(H).ravel(), np.log(E).ravel())[0, 1]),
}
# noise of H per position (Poisson in hits; ToT spread): split pixels into halves
hh = []
for iz in range(21):
    for iy in range(21):
        m1 = good.copy()
        m1[:, 1::2] = False
        m2 = good.copy()
        m2[:, ::2] = False
        h1 = FT[iz, iy][m1].sum() / F[iz, iy][m1].sum()
        h2 = FT[iz, iy][m2].sum() / F[iz, iy][m2].sum()
        hh.append(np.log(h1 / h2))
out["lnH_halfsplit_rms_per_position"] = float(np.std(hh) / 2)
json.dump(out, open(os.path.join(OUT, "flats_summary.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))
np.savez(os.path.join(OUT, "red", "flatmaps.npz"), M=M, H=H, Gm=Gm, E=E, thz=thz, thy=thy, tflat=tflat)

fig, ax = plt.subplots(2, 3, figsize=(14, 8.5))
ext = [thz.min() - 0.5, thz.max() + 0.5, thy.min() - 0.5, thy.max() + 0.5]
for a_, img, t, cm in ((ax[0, 0], M.T, "flat mean counts / 60 s", "viridis"),
                       (ax[0, 1], E.T, "emission profile = flat / geometry (cos/r^2), centre = 1", "viridis"),
                       (ax[0, 2], H.T, "mean ToT per hit (iToT / Event), flats", "magma")):
    im = a_.imshow(img, origin="lower", extent=ext, cmap=cm)
    a_.set_xlabel("emission angle along lab z (iz) [deg]")
    a_.set_ylabel("emission angle along lab y (iy) [deg]")
    a_.set_title(t, fontsize=9)
    plt.colorbar(im, ax=a_, shrink=0.8)
th = thz[:, 10]
ax[1, 0].plot(thz[:, 10], E[:, 10], "o-", label="E along z (iy = 10)")
ax[1, 0].plot(thy[10], E[10], "s-", label="E along y (iz = 10)")
ax[1, 0].plot(thz[:, 10], Gm[:, 10], "k--", label="geometry factor alone")
ax[1, 0].set_xlabel("angle [deg]")
ax[1, 0].set_ylabel("relative")
ax[1, 0].legend(fontsize=8)
ax[1, 0].set_title("flat / geometry vs angle", fontsize=9)
ax[1, 1].plot(thz[:, 10], H[:, 10] / H[10, 10], "o-", label="ToT/hit along z (iy = 10)")
ax[1, 1].plot(thy[10], H[10] / H[10, 10], "s-", label="ToT/hit along y (iz = 10)")
ax[1, 1].set_xlabel("angle [deg]")
ax[1, 1].set_ylabel("ToT/hit relative to centre")
ax[1, 1].legend(fontsize=8)
ax[1, 1].set_title(f"energy proxy; half-split noise {out['lnH_halfsplit_rms_per_position']*100:.3f}% per position", fontsize=9)
sc = ax[1, 2].scatter(np.log(E).ravel(), np.log(H).ravel(), c=thz.ravel(), cmap="coolwarm", s=12)
ax[1, 2].set_xlabel("ln emission profile E")
ax[1, 2].set_ylabel("ln ToT/hit")
plt.colorbar(sc, ax=ax[1, 2], label="theta_z [deg]")
ax[1, 2].set_title("energy proxy vs flux, all 441 flats", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_flats_grid.png"), dpi=110)
print("saved")
