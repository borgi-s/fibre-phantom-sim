"""Centring geometry for the V0..V3 glass-fibre bar CT alignment helper."""
import argparse
import os
import re
import warnings

import numpy as np

DET_PX_MM = 0.055
N_PX = 256
BAR_A_MM = 1.27
BAR_B_MM = 1.09
M_DEFAULT = 7.9
DITHER_PX = 2.0
EDGE_TARGET_PX = 2.0
END_TOUCH_FRAC = 0.05


def px_um(m=M_DEFAULT):
    """Effective pixel size at the sample in um."""
    return DET_PX_MM * 1000.0 / m


def _left_edge(a, amax):
    """Zero crossing (index units) of the outer ramp of attenuation a from the left."""
    if a[0] > END_TOUCH_FRAC * amax:
        return float("nan")
    above = np.flatnonzero(a >= 0.2 * amax)
    if above.size == 0:
        return float("nan")
    i0 = above[0]
    i1 = i0
    while i1 + 1 < len(a) and a[i1 + 1] <= 0.6 * amax and a[i1 + 1] >= a[i1]:
        i1 += 1
    if i1 - i0 + 1 >= 2:
        idx = np.arange(i0, i1 + 1)
    else:
        k = np.flatnonzero(a >= 0.5 * amax)[0]
        if k == 0:
            return float("nan")
        idx = np.array([k - 1, k])
    slope, icpt = np.polyfit(idx, a[idx], 1)
    x0 = -icpt / slope if slope > 0 else float("nan")
    return float(x0) if x0 >= 0 else float("nan")  # edge beyond the detector end


def bar_edges(profile, level=None):
    """Silhouette (left, right) edges in pixel index units, by ramp extrapolation.

    Works in attenuation a = -ln(T) = mu*L; L is piecewise linear in x for a polygon, so
    the outer ramp of a is linear and its zero crossing is the true silhouette edge for
    any mu. Per side a line is fitted to the outermost ramp samples with a in
    [0.2, 0.6]*a_max (a_max = 95th percentile of a); a face-on step edge (fewer than 2
    such samples) uses the two samples straddling 0.5*a_max. An edge is NaN if the
    outermost detector sample on that side already has a > 0.05*a_max (bar reaches the
    detector end), or if the extrapolated edge lies outside the detector. `level` is accepted for compatibility and ignored.
    """
    p = np.asarray(profile, float)
    a = -np.log(np.clip(p, 1e-6, None))
    amax = np.percentile(a, 95)
    if amax <= 0:
        return float("nan"), float("nan")
    left = _left_edge(a, amax)
    r = _left_edge(a[::-1], amax)
    right = float("nan") if np.isnan(r) else float(len(p) - 1 - r)
    return left, right


def concentric_offsets(centres, m=M_DEFAULT):
    """Centring offsets from bar centres (px) at theta = 0, 90, 180, 270.

    m is the magnification used for the um conversion. Raises ValueError for a missing
    angle or for two keys that are the same angle mod 360.
    """
    c = {}
    for k, v in centres.items():
        key = (round(float(k), 6) % 360.0) % 360.0
        if key in c:
            raise ValueError(f"duplicate angle {key} (mod 360) in centres")
        c[key] = float(v)
    missing = [a for a in (0.0, 90.0, 180.0, 270.0) if a not in c]
    if missing:
        raise ValueError(f"missing centre angles (deg): {missing}")
    c0, c90, c180, c270 = c[0.0], c[90.0], c[180.0], c[270.0]
    s_a, s_b = (c0 - c180) / 2.0, (c90 - c270) / 2.0
    ax_a, ax_b = (c0 + c180) / 2.0, (c90 + c270) / 2.0
    return {
        "s_a_px": s_a, "s_b_px": s_b,
        "axis_px": (ax_a + ax_b) / 2.0, "axis_mismatch_px": ax_a - ax_b,
        "s_a_um": s_a * px_um(m), "s_b_um": s_b * px_um(m),
    }


def ys_correction_mm(axis_px, m=M_DEFAULT, ys_sign=+1, target_px=127.5):
    """ys move (mm) that puts the rotation axis on target_px."""
    return ys_sign * (target_px - axis_px) * DET_PX_MM / m


def bar_width_model(theta_deg, phi_deg, a_mm=BAR_A_MM, b_mm=BAR_B_MM):
    """Projected bar width (mm) at rotation theta for orientation phi."""
    al = np.deg2rad(np.asarray(theta_deg, float) - phi_deg)
    return a_mm * np.abs(np.cos(al)) + b_mm * np.abs(np.sin(al))


def fit_orientation(widths_px, m=M_DEFAULT):
    """Bar orientation phi in [0, 180) (deg) from measured widths (px) per angle."""
    th = np.array(list(widths_px.keys()), float)
    w = np.array(list(widths_px.values()), float)
    if not np.all(np.isfinite(w)):
        raise ValueError("non-finite width; an edge is truncated")
    mod = np.round(th % 180.0, 6)
    if len(np.unique(mod)) < 3:
        raise ValueError("need at least 3 distinct angles mod 180")
    if np.all(np.isclose(mod % 90.0, 0.0) | np.isclose(mod % 90.0, 90.0)):
        raise ValueError("angles that are all multiples of 90 cannot fix the orientation")
    scale = m / DET_PX_MM
    step = 0.05
    grid = np.arange(0.0, 180.0, step)
    cost = np.array([np.sum((bar_width_model(th, g) * scale - w) ** 2) for g in grid])
    k = int(np.argmin(cost))
    y0, y1, y2 = cost[k - 1], cost[k], cost[(k + 1) % len(grid)]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den > 0 else 0.0
    return float((grid[k] + off * step) % 180.0)


def widest_angles(phi_deg):
    """Rotation angles (sorted, [0, 360)) of maximum projected width."""
    d = float(np.rad2deg(np.arctan2(BAR_B_MM, BAR_A_MM)))
    return sorted(float(x % 360.0) for x in (phi_deg + d, phi_deg - d,
                                              phi_deg + d + 180.0, phi_deg - d + 180.0))


def fov_margins(left_px, right_px, dither_px=DITHER_PX):
    """(left, right) free margins in px after the dither; NaN edge gives -inf."""
    lm = left_px + 0.5 - dither_px
    rm = (N_PX - 0.5) - right_px - dither_px
    return (float("-inf") if np.isnan(lm) else float(lm),
            float("-inf") if np.isnan(rm) else float(rm))


def margins_ok(left_px, right_px):
    lm, rm = fov_margins(left_px, right_px)
    return lm >= EDGE_TARGET_PX and rm >= EDGE_TARGET_PX


# ---------------------------------------------------------------- Pixet files, face, M, zs

_EVENT_RE = re.compile(r"^(.+?)_e(\d+)s_(\d\d_\d\d_\d\d_\d\d_\d\d_\d\d)_Event\.txt$")


def read_event(path):
    """256 x 256 int64 frame from a Pixet _Event.txt (whitespace-separated integers)."""
    with open(path, "r", encoding="utf-8") as f:
        a = np.array(f.read().split(), dtype=np.int64)
    assert a.size == N_PX * N_PX, (path, a.size)
    return a.reshape(N_PX, N_PX)


def exposure_from_name(path):
    """Exposure (s) from the _e<NN>s_ token of a Pixet file name; None if absent."""
    m = _EVENT_RE.match(os.path.basename(path))
    return float(m.group(2)) if m else None


def transmission(img, flat, t_img, t_flat):
    """(img / t_img) / (flat / t_flat); flat pixels <= 0 give NaN."""
    img = np.asarray(img, float)
    flat = np.asarray(flat, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (img / t_img) / np.where(flat > 0, flat / t_flat, np.nan)


def horiz_profile(T, band, horiz_axis=0):
    """nanmedian over the vertical band (lo, hi); 256 values along horiz_axis.

    The median keeps a hot or dead pixel from skewing the profile; a row that is NaN
    throughout the band gives NaN."""
    lo, hi = band
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if horiz_axis == 0:
            return np.nanmedian(T[:, lo:hi], axis=1)
        return np.nanmedian(T[lo:hi, :], axis=0)


def face_edge(vprofile):
    """Sub-pixel position of the single half-level air/bar transition."""
    v = np.asarray(vprofile, float)
    hi, lo = np.nanpercentile(v, 95), np.nanpercentile(v, 5)
    if not hi - lo > 0.1 * abs(hi):
        raise ValueError("no air/bar contrast in the profile")
    half = 0.5 * (hi + lo)
    below = v < half
    idx = np.flatnonzero(below[1:] != below[:-1])
    if idx.size != 1:
        raise ValueError(f"expected one air/bar transition, found {idx.size}")
    i = int(idx[0])
    return float(i + (v[i] - half) / (v[i] - v[i + 1]))


def image_shift_px(p_a, p_b):
    """Sub-pixel lag of p_b relative to p_a; positive if p_b is p_a moved to higher index."""
    a = np.asarray(p_a, float)
    b = np.asarray(p_b, float)
    a = np.nan_to_num(np.nanpercentile(a, 95) - a)   # zero air baseline: exact zero padding
    b = np.nan_to_num(np.nanpercentile(b, 95) - b)
    if not (a.std() > 0 and b.std() > 0):
        return 0.0
    c = np.correlate(b, a, mode="full")
    k = int(np.argmax(c))
    off = 0.0
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        if den < 0:
            off = 0.5 * (c[k - 1] - c[k + 1]) / den
    return float(k - (len(a) - 1) + off)


def m_from_shift(shift_px, d_mm):
    """Magnification from an image shift (px) for a sample move d_mm."""
    return abs(shift_px) * DET_PX_MM / abs(d_mm)


def zs_scale(face_a_px, face_b_px, dzs_mm, m=M_DEFAULT):
    """Measured / commanded zs move (face shift in px converted with m)."""
    return abs(face_b_px - face_a_px) * DET_PX_MM / m / abs(dzs_mm)


# ---------------------------------------------------------------- CLI

def _band(s):
    lo, hi = s.split(":")
    return int(lo), int(hi)


def _expo(path, override, what):
    t = override if override is not None else exposure_from_name(path)
    if t is None:
        raise SystemExit(f"cannot read exposure from {os.path.basename(path)}; give --t-{what}")
    return t


def _T(path, a):
    return transmission(read_event(path), read_event(a.flat),
                        _expo(path, a.t_img, "img"), _expo(a.flat, a.t_flat, "flat"))


def _cmd_ystep(a):
    ta, tb = _T(a.a, a), _T(a.b, a)
    sh = {ax: image_shift_px(horiz_profile(ta, a.band, ax), horiz_profile(tb, a.band, ax))
          for ax in (0, 1)}
    for ax in (0, 1):
        print(f"shift along axis {ax}: {sh[ax]:+.3f} px")
    if max(abs(v) for v in sh.values()) < 0.5:
        print("no shift detected on either axis (both |shift| < 0.5 px)")
        return 0
    ax = max(sh, key=lambda k: abs(sh[k]))
    print(f"moved axis: {ax}  sign: {'+' if sh[ax] >= 0 else '-'}  "
          f"M = {m_from_shift(sh[ax], a.dys):.3f}")
    return 0


def _fmt(x, spec):
    return "TRUNC" if np.isnan(x) else format(x, spec)


def _cmd_centre(a):
    angles, paths = [], []
    for s in a.img:
        ang, p = s.split(":", 1)
        angles.append(float(ang))
        paths.append(p)
    print(f"{'angle':>6} {'left':>8} {'right':>8} {'centre':>8} {'width_um':>9} "
          f"{'marg_L':>7} {'marg_R':>7}  status")
    centres, widths, any_fail = {}, {}, False
    for ang, p in zip(angles, paths):
        left, right = bar_edges(horiz_profile(_T(p, a), a.band, a.horiz_axis))
        lm, rm = fov_margins(left, right)
        ok = margins_ok(left, right)
        any_fail |= not ok
        centre, width = (left + right) / 2, right - left
        centres[ang], widths[ang] = centre, width
        print(f"{ang:6.1f} {_fmt(left, '.2f'):>8} {_fmt(right, '.2f'):>8} "
              f"{_fmt(centre, '.2f'):>8} {_fmt(width * px_um(a.m), '.0f'):>9} "
              f"{_fmt(lm if not np.isnan(left) else np.nan, '.1f'):>7} "
              f"{_fmt(rm if not np.isnan(right) else np.nan, '.1f'):>7}  "
              f"{'OK' if ok else 'FAIL'}")
    try:
        o = concentric_offsets(centres, a.m)
    except ValueError as e:
        print(f"offsets unavailable: {e}")
        return 1
    bad = [ang for ang in centres if not np.isfinite(centres[ang])]
    if bad:
        print("offsets unavailable (truncated view at "
              + ", ".join(f"{x:g}" for x in bad) + ")")
        return 1
    print(f"screw offsets (um): a {o['s_a_um']:+.1f}  b {o['s_b_um']:+.1f}")
    print(f"axis: {o['axis_px']:.2f} px (a/b mismatch {o['axis_mismatch_px']:+.2f} px)")
    print(f"ys move: {ys_correction_mm(o['axis_px'], a.m, a.ys_sign):+.4f} mm")
    mod = {round(t % 180.0, 6) for t in angles}
    if len(mod) >= 3 and any(not np.isclose(t % 90.0, 0.0) for t in mod):
        try:
            phi = fit_orientation(widths, a.m)
            print(f"phi: {phi:.2f} deg; widest angles: "
                  + ", ".join(f"{x:.1f}" for x in widest_angles(phi)))
        except ValueError as e:
            print(f"phi unavailable: {e}")
    else:
        print("phi needs the 45 deg views (>= 3 distinct angles mod 180, not all multiples of 90)")
    return 1 if any_fail else 0


def _face(path, a):
    return face_edge(horiz_profile(_T(path, a), a.hband, 1 - a.horiz_axis))


def _cmd_face(a):
    f = _face(a.img, a)
    print(f"face at vertical px {f:.2f}; zs equivalent {f * DET_PX_MM / a.m:.4f} mm (M = {a.m})")
    return 0


def _cmd_zscale(a):
    fa, fb = _face(a.a, a), _face(a.b, a)
    print(f"face a {fa:.2f} px, face b {fb:.2f} px, shift {fb - fa:+.2f} px")
    print(f"zs scale (measured/commanded): {zs_scale(fa, fb, a.dzs, a.m):.4f}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="CT centring helper for the glass-fibre bar.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, band="--band"):
        p.add_argument("--flat", required=True)
        p.add_argument(band, type=_band, default=(100, 156), dest="band" if band == "--band" else "hband")
        p.add_argument("--t-img", type=float, default=None)
        p.add_argument("--t-flat", type=float, default=None)
        p.add_argument("--horiz-axis", type=int, choices=(0, 1), default=0)
        p.add_argument("--m", type=float, default=M_DEFAULT)

    p = sub.add_parser("ystep")
    common(p)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--dys", type=float, required=True)
    p.set_defaults(fn=_cmd_ystep)

    p = sub.add_parser("centre")
    common(p)
    p.add_argument("--img", action="append", required=True, metavar="ANGLE:PATH")
    p.add_argument("--ys-sign", type=int, choices=(-1, 1), default=1)
    p.set_defaults(fn=_cmd_centre)

    p = sub.add_parser("face")
    common(p, "--hband")
    p.add_argument("--img", required=True)
    p.set_defaults(fn=_cmd_face)

    p = sub.add_parser("zscale")
    common(p, "--hband")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--dzs", type=float, required=True)
    p.set_defaults(fn=_cmd_zscale)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
