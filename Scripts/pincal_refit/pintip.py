"""Pin-tip localisation for the 260507 geometry-pin calibration.

Method A (edge fits): per detector column, fit the dark pin cross-section with
two error-function edges (shared blur sigma) -> top/bottom edge rows. The
centreline c(u)=(v1+v2)/2 is fitted with a quadratic near the tip and evaluated
at the tip column. Tip column u_tip = 50% crossing of an erf fitted to the
transmission profile sampled along the centreline.
Method B (cross-check): u_tip from extrapolating the fitted width w(u) to 0,
and v from the transmission-weighted centroid of the dark region within 25 px
of the tip.
Outputs tips.json.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import median_filter, map_coordinates, label
from scipy.optimize import least_squares
from scipy.special import erf
from common import load_frames, OUT, PIX

frames = load_frames()
stack = np.stack([f["img"] for f in frames])

# ---- bad pixel map: outliers vs 3x3 median in most frames
dev = []
for im in stack:
    mf = median_filter(im, 3)
    dev.append(np.abs(im - mf) > 6 * np.sqrt(np.maximum(mf, 4)) + 3)
dev = np.mean(dev, axis=0)
bad = dev > 0.5
print("bad pixels:", int(bad.sum()))


def clean(im):
    mf = median_filter(im, 5)
    out = im.copy()
    out[bad] = mf[bad]
    return out


def background(im, mask_pin):
    """2-D quadratic background from pixels away from the pin."""
    vv, uu = np.mgrid[0:256, 0:256]
    sel = ~mask_pin & ~bad
    x = (uu[sel] - 127.5) / 128
    y = (vv[sel] - 127.5) / 128
    A = np.c_[np.ones_like(x), x, y, x * x, x * y, y * y]
    coef = np.linalg.lstsq(A, im[sel], rcond=None)[0]
    X = (uu - 127.5) / 128
    Y = (vv - 127.5) / 128
    return coef[0] + coef[1] * X + coef[2] * Y + coef[3] * X * X + coef[4] * X * Y + coef[5] * Y * Y


Phi = lambda t: 0.5 * (1 + erf(t / np.sqrt(2)))


def fit_column(prof, I0col, v_guess1, v_guess2):
    """Fit counts along one column: I0*(1-(1-tm)*(Phi((v-v1)/s)-Phi((v-v2)/s)))."""
    v = np.arange(256, dtype=float)
    lo = int(max(0, v_guess1 - 12))
    hi = int(min(256, v_guess2 + 13))
    vv = v[lo:hi]
    y = prof[lo:hi]
    I0 = I0col[lo:hi]
    w = 1 / np.sqrt(np.maximum(y, 1))

    def model(p):
        v1, v2, s, tm, g = p
        return g * I0 * (1 - (1 - tm) * (Phi((vv - v1) / s) - Phi((vv - v2) / s)))

    p0 = [v_guess1, v_guess2, 0.8, 0.03, 1.0]
    r = least_squares(lambda p: (model(p) - y) * w, p0,
                      bounds=([lo - 5, lo - 5, 0.2, 0.0, 0.7], [hi + 5, hi + 5, 5, 0.5, 1.3]))
    J = r.jac
    try:
        cov = np.linalg.inv(J.T @ J) * (np.sum(r.fun ** 2) / max(1, len(y) - 5))
        err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(5, np.nan)
    return r.x, err


results = []
for f, raw in zip(frames, stack):
    im = clean(raw)
    # first-pass mask: dark pixels
    sm = median_filter(im, 3)
    thr0 = 0.5 * np.median(sm)
    m0 = sm < thr0
    lab, n = label(m0)
    if n == 0:
        results.append(dict(idx=f["idx"], found=False))
        print(f["idx"], "no pin")
        continue
    sizes = np.bincount(lab.ravel())[1:]
    k = np.argmax(sizes) + 1
    if sizes[k - 1] < 200:
        results.append(dict(idx=f["idx"], found=False))
        print(f["idx"], "no pin (largest dark blob", sizes[k - 1], ")")
        continue
    pin = lab == k
    from scipy.ndimage import binary_dilation
    B = background(im, binary_dilation(pin, iterations=6))
    T = im / B
    cols = np.where(pin.any(axis=0))[0]
    u_end = cols.max()
    # per-column edge fits
    colres = []
    for u in range(0, u_end + 1):
        rr = np.where(pin[:, u])[0]
        if len(rr) < 1:
            continue
        p, e = fit_column(im[:, u], B[:, u], rr.min() - 0.5, rr.max() + 0.5)
        colres.append([u, *p, *e])
    colres = np.array(colres)
    U = colres[:, 0]
    v1, v2, sg = colres[:, 1], colres[:, 2], colres[:, 3]
    ev1, ev2 = colres[:, 6], colres[:, 7]
    c = 0.5 * (v1 + v2)
    wdt = v2 - v1
    ec = 0.5 * np.sqrt(ev1 ** 2 + ev2 ** 2)
    # tip column, method A: erf along the centreline (iterate once)
    good = (wdt > 3) & np.isfinite(ec) & (ec < 0.5)
    uu_fit = U[good]
    sel = uu_fit > uu_fit.max() - 60
    cc = np.polyfit(uu_fit[sel], c[good][sel], 2, w=1 / np.maximum(ec[good][sel], 0.01))
    utip = float(u_end)
    for it in range(3):
        us = np.arange(utip - 10, min(255, utip + 10) + 0.001, 0.25)
        vs = np.polyval(cc, us)
        tline = map_coordinates(T, [vs, us], order=1)
        r = least_squares(lambda p: p[0] + (p[1] - p[0]) * Phi((us - p[2]) / p[3]) - tline,
                          [0.05, 1.0, utip, 1.0], bounds=([-0.5, 0.5, utip - 10, 0.2], [0.6, 1.5, utip + 10, 6]))
        utip_new = r.x[2]
        if abs(utip_new - utip) < 0.01:
            utip = utip_new
            break
        utip = utip_new
    # uncertainty of utip from jacobian
    J = r.jac
    cov = np.linalg.inv(J.T @ J) * (np.sum(r.fun ** 2) / max(1, len(us) / 4 - 4))  # /4: 0.25 px oversampling
    eutip = float(np.sqrt(cov[2, 2]))
    # centreline refit with columns within 60 px of the tip, evaluate at tip
    sel2 = good & (U > utip - 60) & (U < utip - 1.5)
    cc = np.polyfit(U[sel2], c[sel2], 2, w=1 / np.maximum(ec[sel2], 0.01))
    vt = float(np.polyval(cc, utip))
    # bootstrap-ish uncertainty: covariance of polyfit
    _, Vc = np.polyfit(U[sel2], c[sel2], 2, w=1 / np.maximum(ec[sel2], 0.01), cov="unscaled")
    xv = np.array([utip ** 2, utip, 1.0])
    rchi = np.sum(((c[sel2] - np.polyval(cc, U[sel2])) / np.maximum(ec[sel2], 0.01)) ** 2) / max(1, sel2.sum() - 3)
    evt = float(np.sqrt(xv @ Vc @ xv * max(rchi, 1)))
    slope_at_tip = float(2 * cc[0] * utip + cc[1])
    # centreline at a fixed offset 30 px behind the tip (alternative point)
    v_back30 = float(np.polyval(cc, utip - 30))
    # method B: width extrapolation (linear fit of width for 3 < w < 20 px, near tip)
    selw = good & (U > utip - 25) & (U < utip - 2)
    pw = np.polyfit(U[selw], wdt[selw], 2)
    roots = np.roots(pw)
    roots = roots[np.isreal(roots)].real
    utipB = float(roots[np.argmin(np.abs(roots - utip))]) if len(roots) else np.nan
    # method B v: attenuation-weighted centroid within 25 px of tip
    vv_, uu_ = np.mgrid[0:256, 0:256]
    reg = (uu_ > utip - 25) & (uu_ <= min(255, utip + 5)) & (np.abs(vv_ - vt) < 25)
    a = np.clip(1 - T, 0, None) * reg
    vB = float((a * vv_).sum() / a.sum())
    res = dict(idx=f["idx"], found=True, xs=f["xs"], ys=f["ys"], yd=f["yd"], zs=f["zs"],
               u_tip=float(utip), eu_tip=eutip, v_tip=vt, ev_tip=evt, tip_sigma_u=float(r.x[3]),
               u_tipB=utipB, v_B=vB, slope=slope_at_tip, v_back30=v_back30,
               edge_sigma_med=float(np.median(sg[good][-60:])), width_at_tip_minus30=float(np.interp(utip - 30, U, wdt)),
               I0_med=float(np.median(B)), n_cols=int(sel2.sum()), rchi_c=float(rchi))
    results.append(res)
    np.save(os.path.join(OUT, f"cols_{f['idx']:02d}.npy"), colres)
    print(f"{f['idx']:2d} xs={f['xs']:6.1f} ys={f['ys']:9.4f} yd={f['yd']:6.1f}  u={utip:8.3f}+-{eutip:.3f} (B {utipB:8.3f})"
          f"  v={vt:8.3f}+-{evt:.3f} (B {vB:8.3f})  slope={slope_at_tip:+.4f} sig_edge={res['edge_sigma_med']:.2f} rchi={rchi:.2f}")

with open(os.path.join(OUT, "tips.json"), "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=1)
