"""Detector shift after the remount: cf_helrepeat images (HR_<k>) vs the helical views (CTH_<k>).

Same sample, same motor DIAL positions, so any image displacement comes from the detector (constant
over the 4 view angles) or from the sample / rotation stage (varies with the angle). For each view:
-ln(I / own flat) (HR / HRFlat_post, CTH / CTHFlat_post), band-passed; whole-image shift and the shifts of
4 quadrants -> similarity fit (shift, rotation, scale). Flats: level, gradient direction, footprint.
Motor check: dial and user of every motor, HR minus CTH.
Usage: hrcheck.py <HR data folder or zip> [--ref helical zip] [--out dir]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.signal.windows import tukey
from skimage.registration import phase_cross_correlation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detcheck as dc  # noqa: E402

VIEWS = ["1941", "1991", "2041", "2091"]
PIXMM = 0.055


def mlog(src, e, fsrc, fe, mask):
    a = dc.read_counts(src, e) / e["exp"]
    f = dc.read_counts(fsrc, fe) / fe["exp"]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = a / f
    t = np.where(mask | ~np.isfinite(t) | (t <= 0), np.nan, t)
    m = -np.log(t)
    fill = ndimage.median_filter(np.nan_to_num(m, nan=np.nanmedian(m)), 5)
    return np.where(np.isnan(m), fill, m), a, f


def band(x):
    return ndimage.gaussian_filter(x, 1.0) - ndimage.gaussian_filter(x, 20)


def reg(a, b):
    """shift (drow, dcol) of b's content relative to a."""
    n0, n1 = a.shape
    w = np.outer(tukey(n0, 0.3), tukey(n1, 0.3))
    s, err, _ = phase_cross_correlation(a * w, b * w, upsample_factor=50, normalization=None)
    return -np.asarray(s, float), float(err)


def similarity(pts, d):
    """least squares d = t + (s - 1) * p + theta * perp(p); p relative to the centre."""
    A, y = [], []
    for (r, c), (dr, dcl) in zip(pts, d):
        A.append([1, 0, r, -c])
        y.append(dr)
        A.append([0, 1, c, r])
        y.append(dcl)
    x, *_ = np.linalg.lstsq(np.array(A, float), np.array(y), rcond=None)
    return dict(shift_rows=x[0], shift_cols=x[1], scale=1 + x[2], rot_deg=float(np.degrees(x[3])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--ref", default=os.path.join(os.path.expanduser("~"), "Downloads", "261123_ct_rod_helical (1).zip"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or (a.data[:-4] if a.data.lower().endswith(".zip") else a.data) + "_hrcheck"
    os.makedirs(out, exist_ok=True)
    src, ref = dc.Source(a.data), dc.Source(a.ref)
    hi, ri = dc.index_images(src), dc.index_images(ref)
    hf, rf = dc.latest(hi, "HRFlat_post"), dc.latest(ri, "CTHFlat_post")
    rf_all = dc.combined(ri, "CTHFlat_post")
    res = {"views": {}, "motors": {}}
    flat_h = dc.read_counts(src, hf) / hf["exp"]
    flat_r = dc.read_counts(ref, rf_all) / rf_all["exp"]
    mask = dc.dead_mask(flat_h, flat_r)
    for v in VIEWS:
        eh, er = dc.latest(hi, "HR_" + v), dc.latest(ri, "CTH_" + v)
        if eh is None or er is None:
            print("missing", v, eh is None, er is None)
            continue
        mh, _, _ = mlog(src, eh, src, hf, mask)
        mr, _, _ = mlog(ref, er, ref, rf, mask)
        bh, br = band(mh), band(mr)
        d, err = reg(br, bh)
        pts, ds = [], []
        for r0 in (0, 128):
            for c0 in (0, 128):
                dq, _ = reg(br[r0:r0 + 128, c0:c0 + 128], bh[r0:r0 + 128, c0:c0 + 128])
                pts.append((r0 + 63.5 - 127.5, c0 + 63.5 - 127.5))
                ds.append(dq)
        sim = similarity(pts, ds)
        back = ndimage.shift(bh, -d, order=1, mode="nearest")
        inner = (slice(20, 236), slice(20, 236))
        cc = float(np.corrcoef(br[inner].ravel(), back[inner].ravel())[0, 1])
        plh, plr = dc.read_poslog(src, eh["poslog"]), dc.read_poslog(ref, er["poslog"])
        res["views"][v] = dict(shift_px=d.tolist(), err=err, corr_after=cc, quadrant_shifts=[q.tolist() for q in ds],
                               similarity={k: float(x) for k, x in sim.items()},
                               tzs_hr=dc.motor(plh, "tzs"), tzs_cth=dc.motor(plr, "tzs"),
                               mean_mlog_hr=float(mh[inner].mean()), mean_mlog_cth=float(mr[inner].mean()))
        for mne, (u, dl) in plh["motors"].items():
            if mne in plr["motors"]:
                u0, d0 = plr["motors"][mne]
                if abs(dl - d0) > 1e-4 or abs(u - u0) > 1e-4:
                    res["motors"].setdefault(v, {})[mne] = dict(user_hr=u, user_cth=u0, dial_hr=dl, dial_cth=d0,
                                                                ddial=dl - d0, duser=u - u0)
        print(v, "shift rows %+.2f cols %+.2f px" % tuple(d), "rot %.3f deg scale %.4f" % (sim["rot_deg"], sim["scale"]),
              "corr %.3f" % cc, flush=True)
    sh = np.array([res["views"][v]["shift_px"] for v in res["views"]])
    th = np.radians([res["views"][v]["tzs_cth"] for v in res["views"]])
    if len(sh) >= 3:
        A = np.c_[np.ones(len(th)), np.cos(th), np.sin(th)]
        fr, *_ = np.linalg.lstsq(A, sh[:, 0], rcond=None)
        res["rows_fit_const_cos_sin_px"] = fr.tolist()
    res["mean_shift_px"] = sh.mean(0).tolist()
    res["spread_px"] = sh.std(0).tolist()
    res["detector_shift_mm_if_constant"] = (-sh.mean(0) * PIXMM).tolist()
    # flats
    inner = (slice(32, 224), slice(32, 224))
    res["flat"] = dict(level_hr=float(np.median(flat_h[inner])), level_cth=float(np.median(flat_r[inner])),
                       ratio=float(np.median(flat_h[inner]) / np.median(flat_r[inner])),
                       dead_hr=int((flat_h <= 0).sum()), dead_cth=int((flat_r <= 0).sum()))
    gl = [ndimage.gaussian_filter(np.where(mask, np.median(f), f), 12) for f in (flat_h, flat_r)]
    for k, g in zip(("hr", "cth"), gl):
        rr, cc_ = np.mgrid[0:256, 0:256]
        A = np.c_[np.ones(256 * 256), (rr - 127.5).ravel(), (cc_ - 127.5).ravel()]
        x, *_ = np.linalg.lstsq(A, (g / np.median(g)).ravel(), rcond=None)
        res["flat"]["grad_%s_per_100px" % k] = [float(x[1] * 100), float(x[2] * 100)]
    res["flat"]["shift_px_lowpass"] = reg(gl[1] - gl[1].mean(), gl[0] - gl[0].mean())[0].tolist()
    print("mean shift rows/cols px", np.round(sh.mean(0), 2), "spread", np.round(sh.std(0), 2))
    print("detector shift if constant (mm, yd/zd sense)", np.round(-sh.mean(0) * PIXMM, 4))
    print("flat", {k: (np.round(v, 4) if not isinstance(v, int) else v) for k, v in res["flat"].items()})
    print("motor differences", json.dumps(res["motors"], indent=1))
    json.dump(res, open(os.path.join(out, "hrcheck.json"), "w", encoding="utf-8"), indent=1)
    print("wrote", os.path.join(out, "hrcheck.json"))


if __name__ == "__main__":
    main()
