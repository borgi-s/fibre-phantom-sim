"""Projection-space check of the blurred B2 data against the stepped V1 data (same bar position).

Motion along the beam hardly changes the central view (ray along the bar), so B2 and V1 must agree
there at fibre scale; off-axis views lose detail as the ray path through the moving bar changes.
For each view: -ln(P/F) (exposure-scaled), DoG 1/4 px band, best-magnification match of B2 to V1
(scale 0.97..1.03 about the image centre), correlation and band std ratio.
Usage: r17_blur_projection_check.py <rod261113 dir>
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

D = sys.argv[1]
F = np.load(os.path.join(D, "data", "flats.npy")).astype(np.float32)  # 60 s flats, [iz, iy, 256, 256]
V = np.load(os.path.join(D, "data", "V1.npy"), mmap_mode="r")
B = np.load(os.path.join(D, "data_blur", "B2.npy"), mmap_mode="r")
bad = np.load(os.path.join(D, "data", "badpix.npy")).astype(bool)
print("shapes", F.shape, V.shape, V.dtype, B.shape, B.dtype)


def mlog(P, Fv, tp, tf=60.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (P / tp) / (Fv / tf)
    t = np.where(bad | ~np.isfinite(t) | (t <= 0), np.nan, t)
    m = -np.log(t)
    fill = ndi.median_filter(np.nan_to_num(m, nan=np.nanmedian(m)), 5)
    return np.where(np.isnan(m), fill, m)


def band(x):
    return ndi.gaussian_filter(x, 1.0) - ndi.gaussian_filter(x, 4.0)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def zoom_about_centre(x, s):
    c = (np.array(x.shape) - 1) / 2
    return ndi.affine_transform(x, np.eye(2) / s, offset=c - c / s, order=1, mode="nearest")


inner = (slice(30, 226), slice(30, 226))
out = {}
views = {"centre (10,10)": 220, "1 step (10,11)": 221, "3 steps (10,13)": 223, "6 steps (10,16)": 226,
         "10 steps (10,20)": 230, "corner (0,0)": 0, "corner (20,20)": 440}
for name, k in views.items():
    k = divmod(k, 21)
    mv = mlog(V[k].astype(np.float32), F[k], 90.0)
    mb = mlog(B[k].astype(np.float32), F[k], 90.0)
    bv = band(mv)
    best = (-2, None)
    for s in np.linspace(0.97, 1.03, 25):
        bb = band(zoom_about_centre(mb, s))
        c = corr(bv[inner], bb[inner])
        if c > best[0]:
            best = (c, s, float(bb[inner].std() / bv[inner].std()))
    out[name] = {"view": list(k), "band_corr": round(best[0], 3), "scale_B2_to_V1": round(best[1], 4),
                 "band_std_ratio_B2_over_V1": round(best[2], 3),
                 "mean_mlog_V1": round(float(mv[inner].mean()), 4), "mean_mlog_B2": round(float(mb[inner].mean()), 4)}
    print(name, out[name])
json.dump(out, open(os.path.join(D, "results", "blur_projection_check.json"), "w", encoding="utf-8"), indent=1)
