"""QC of run 3 (261113 glass rod): timing, grid-order check, detector metadata, flats,
centre-flat drift, bad pixels, transmission per view, central-view images.

Usage: python -I s03_qc.py OUTDIR
Reads OUTDIR/npy/*.npy + meta.json, writes OUTDIR/qc.json and fig01..fig03 PNGs.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

OUT = sys.argv[1]
NPY = os.path.join(OUT, "npy")
meta = json.load(open(os.path.join(NPY, "meta.json"), encoding="utf-8"))
qc = {}
VOLS = ["V0", "V1", "V2", "V3"]
EXP = {"flats": 60, "V0": 120, "V1": 90, "V2": 90, "V3": 90}

# ---- metadata / timing
from datetime import datetime

for r in meta:
    r["tt"] = datetime.strptime(r["ts"], "%y_%m_%d_%H_%M_%S").timestamp()
qc["detector"] = dict(
    chip=sorted({r["chip"] for r in meta}),
    thr_keV=sorted({round(r["thr"], 3) for r in meta}),
    hv=sorted({r["hv"] for r in meta}),
    type=sorted({r["type"] for r in meta}),
)
qc["groups"] = {}
for g in ["flats"] + VOLS:
    rs = [r for r in meta if r.get("kind") == g]
    t = np.array([r["tt"] for r in rs])
    d = np.diff(t)
    k = np.array([r["k"] for r in rs])[1:]
    row_change = (k % 21) == 0
    acq = np.array([r["acq_time"] for r in rs])
    qc["groups"][g] = dict(
        n=len(rs),
        start=rs[0]["ts"],
        end=rs[-1]["ts"],
        duration_h=round((t[-1] - t[0]) / 3600, 3),
        dt_within_row_median_s=float(np.median(d[~row_change])),
        dt_row_change_median_s=float(np.median(d[row_change])),
        dt_within_row_max_s=float(d[~row_change].max()),
        n_within_row_gaps_gt_row_median=int((d[~row_change] > np.median(d[row_change]) - 5).sum()),
        acq_time_median_s=float(np.median(acq)),
        acq_time_min_max=[float(acq.min()), float(acq.max())],
        n_zero_px_median=float(np.median([r["n_zero"] for r in rs])),
        max_count=int(max(r["max"] for r in rs)),
    )
cf = [r for r in meta if r.get("kind") == "cflat"]
qc["cflat_acq"] = {r["tag"]: r["acq_time"] for r in cf}

# ---- arrays
F = np.load(os.path.join(NPY, "flats.npy")).astype(np.float32)
C = np.load(os.path.join(NPY, "cflats.npy")).astype(np.float32)
cnames = json.load(open(os.path.join(NPY, "cflat_names.json"), encoding="utf-8"))

# bad pixels: dead / hot in the summed flats
fs = F.sum(axis=(0, 1))
med = ndi.median_filter(fs, 5)
dead = fs < 0.2 * np.median(fs)
hot = fs > 3 * med
bad = dead | hot | (np.abs(fs - med) > 0.5 * med)
np.save(os.path.join(NPY, "badpix.npy"), bad)
qc["badpix"] = dict(n_dead=int(dead.sum()), n_hot=int(hot.sum()), n_bad_total=int(bad.sum()))

good = ~bad
inner = np.zeros((256, 256), bool)
inner[8:-8, 8:-8] = True
m_ok = good & inner
qc["cflat_median"] = {n: float(np.median(c[m_ok])) for n, c in zip(cnames, C)}
qc["cflat_mean"] = {n: float(c[m_ok].mean()) for n, c in zip(cnames, C)}
fmean = np.array([[F[iz, iy][m_ok].mean() for iy in range(21)] for iz in range(21)])
qc["flat_grid_mean"] = dict(min=float(fmean.min()), max=float(fmean.max()), centre=float(fmean[10, 10]),
                            first_row_mean=float(fmean[0].mean()), last_row_mean=float(fmean[-1].mean()))

# ---- projections: transmission maps per view
P = {v: np.load(os.path.join(NPY, v + ".npy")).astype(np.float32) for v in VOLS}
Tc = {}
Tmin = {}
Tcorner = {}
sl = (slice(108, 148), slice(108, 148))  # 40x40 centre ROI
for v in VOLS:
    s = EXP[v] / 60.0
    tc = np.zeros((21, 21))
    tm = np.zeros((21, 21))
    tk = np.zeros((21, 21))
    for iz in range(21):
        for iy in range(21):
            T = P[v][iz, iy] / np.maximum(F[iz, iy] * s, 1)
            tc[iz, iy] = np.median(T[sl][good[sl]])
            Ts = ndi.uniform_filter(np.where(good, T, np.median(T)), 9)
            tm[iz, iy] = Ts[inner].min()
            corners = [T[4:24, 4:24], T[4:24, -24:-4], T[-24:-4, 4:24], T[-24:-4, -24:-4]]
            gk = [good[4:24, 4:24], good[4:24, -24:-4], good[-24:-4, 4:24], good[-24:-4, -24:-4]]
            tk[iz, iy] = max(np.median(c[g]) for c, g in zip(corners, gk))
    Tc[v], Tmin[v], Tcorner[v] = tc, tm, tk
    qc.setdefault("T", {})[v] = dict(
        centre_view_centreROI=float(tc[10, 10]),
        centre_view_brightest_corner=float(tk[10, 10]),
        centreROI_min=float(tc.min()), centreROI_max=float(tc.max()),
        corner_over_views_median=float(np.median(tk)),
        sum_counts_ratio_to_V1=None,
    )
tot = {v: float(P[v].sum()) for v in VOLS}
for v in VOLS:
    qc["T"][v]["sum_counts_ratio_to_V1"] = tot[v] / tot["V1"] * (90 / EXP[v])
np.savez(os.path.join(NPY, "Tmaps.npz"), **{f"Tc_{v}": Tc[v] for v in VOLS}, **{f"Tk_{v}": Tcorner[v] for v in VOLS},
         **{f"Tmin_{v}": Tmin[v] for v in VOLS}, fmean=fmean)

# ---- fig01: flats and drift
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
im = ax[0].imshow(fmean, origin="lower", cmap="viridis")
ax[0].set_title("Flat grid: mean counts per view (60 s)")
ax[0].set_xlabel("iy (yd index)"); ax[0].set_ylabel("iz (zd index)")
plt.colorbar(im, ax=ax[0])
order = list(range(len(cnames)))
ax[1].plot(order, [qc["cflat_mean"][n] for n in cnames], "o-")
ax[1].set_xticks(order); ax[1].set_xticklabels([n.replace("CFlat_", "") for n in cnames], rotation=30)
ax[1].set_title("Centre flats (60 s), mean counts")
ax[2].imshow(bad, cmap="gray_r"); ax[2].set_title(f"bad pixels ({int(bad.sum())})")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig01_flats_cflats_badpix.png"), dpi=120); plt.close(fig)

# ---- fig02: transmission maps
fig, ax = plt.subplots(2, 4, figsize=(16, 7.5))
for j, v in enumerate(VOLS):
    im = ax[0, j].imshow(Tc[v], origin="lower", cmap="magma", vmin=0, vmax=max(0.35, Tc[v].max()))
    ax[0, j].set_title(f"{v}: T in centre 40x40 ROI")
    plt.colorbar(im, ax=ax[0, j])
    im = ax[1, j].imshow(Tcorner[v], origin="lower", cmap="magma", vmin=0, vmax=1.2)
    ax[1, j].set_title(f"{v}: T brightest corner ROI")
    plt.colorbar(im, ax=ax[1, j])
for a in ax.ravel():
    a.set_xlabel("iy"); a.set_ylabel("iz")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig02_transmission_vs_view.png"), dpi=110); plt.close(fig)

# ---- fig03: raw central and corner views
fig, ax = plt.subplots(3, 5, figsize=(19, 11))
for j, v in enumerate(VOLS):
    for i, (iz, iy) in enumerate([(10, 10), (10, 20), (20, 20)]):
        T = P[v][iz, iy] / np.maximum(F[iz, iy] * EXP[v] / 60.0, 1)
        T = np.where(good, T, np.nan)
        ax[i, j].imshow(T, cmap="gray", vmin=0, vmax=np.nanpercentile(T, 99.5))
        ax[i, j].set_title(f"{v} view iz{iz} iy{iy}: P/F")
for i, (iz, iy) in enumerate([(10, 10), (10, 20), (20, 20)]):
    ax[i, 4].imshow(np.where(good, F[iz, iy], np.nan), cmap="gray")
    ax[i, 4].set_title(f"flat iz{iz} iy{iy}")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig03_raw_views.png"), dpi=100); plt.close(fig)

json.dump(qc, open(os.path.join(OUT, "qc.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(qc, indent=1))
