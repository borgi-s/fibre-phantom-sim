"""Fibre direction from streak coherence across the 21x21 views, per tile.

A straight fibre seen along its own axis is a dot (low coherence); seen at an
angle it is a streak. The view with minimum streakiness gives the fibre
direction. View (ky, kz) looks along slope (19 ky / SDD, 19 kz / SDD).
Image axes (from tile registration): +sample y -> -row, +sample z -> -col.
"""
import sys, os, json, numpy as np
from scipy import ndimage as ndi
D, OUT = sys.argv[1], sys.argv[2]
SDD = 1124.46
flat = np.load(os.path.join(D, "flats.npy"), mmap_mode="r")
bad = np.load(os.path.join(D, "badpix.npy"))
res = {}
for t in (1, 2, 3, 4):
    P = np.load(os.path.join(D, f"proj_Proj_T{t}_e30.npy"), mmap_mode="r")
    coh = np.zeros((21, 21)); ori = np.zeros((21, 21))
    for iz in range(21):
        for iy in range(21):
            a = -np.log((P[iz, iy].astype(float) / flat[iz, iy].astype(float).clip(1)).clip(1e-3))
            a[bad] = (ndi.gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(ndi.gaussian_filter((~bad).astype(np.float32), 1.5), 1e-6))[bad]  # fill from good neighbours (bad clusters up to 7 px)
            b = ndi.gaussian_filter(a, 1.5) - ndi.gaussian_filter(a, 10)
            gr, gc = ndi.sobel(b, 0), ndi.sobel(b, 1)
            # use only pixels inside the sample (absorbing)
            m = ndi.gaussian_filter(a, 5) > 0.3
            m[:12] = m[-12:] = False; m[:, :12] = m[:, -12:] = False
            Jrr, Jcc, Jrc = (gr * gr)[m].mean(), (gc * gc)[m].mean(), (gr * gc)[m].mean()
            l = np.linalg.eigvalsh(np.array([[Jrr, Jrc], [Jrc, Jcc]]))
            coh[iz, iy] = (l[1] - l[0]) / (l[1] + l[0])
            ori[iz, iy] = 0.5 * np.degrees(np.arctan2(2 * Jrc, Jcc - Jrr))
    iz0, iy0 = np.unravel_index(np.argmin(coh), coh.shape)
    # quadratic fit of coherence^2 around the minimum (5x5 window, clipped)
    zs, ys = np.mgrid[0:21, 0:21]
    w = (abs(zs - iz0) <= 3) & (abs(ys - iy0) <= 3)
    X = np.c_[np.ones(w.sum()), ys[w], zs[w], ys[w] ** 2, zs[w] ** 2, ys[w] * zs[w]]
    cf = np.linalg.lstsq(X, coh[w] ** 2, rcond=None)[0]
    H = np.array([[2 * cf[3], cf[5]], [cf[5], 2 * cf[4]]])
    try:
        yz = np.linalg.solve(H, -cf[1:3])
    except np.linalg.LinAlgError:
        yz = np.array([iy0, iz0], float)
    ky, kz = yz[0] - 10, yz[1] - 10
    res[t] = dict(min_view=[int(iy0) - 10, int(iz0) - 10], fit_k=[float(ky), float(kz)],
                  tilt_y_deg=float(np.degrees(np.arctan(19 * ky / SDD))),
                  tilt_z_deg=float(np.degrees(np.arctan(19 * kz / SDD))),
                  tilt_total_deg=float(np.degrees(np.arctan(19 * np.hypot(ky, kz) / SDD))),
                  coh_min=float(coh.min()), coh_centre=float(coh[10, 10]), coh_max=float(coh.max()))
    np.save(os.path.join(OUT, f"coherence_T{t}.npy"), np.stack([coh, ori]))
    print(t, res[t], flush=True)
json.dump(res, open(os.path.join(OUT, "fibre_direction.json"), "w", encoding="utf-8"), indent=1)
