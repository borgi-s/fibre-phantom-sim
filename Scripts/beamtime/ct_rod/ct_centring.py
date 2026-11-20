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


SMOOTH_PX = 7           # boxcar used only to locate the ramp window
MIN_CONTRAST = 0.05     # minimum a_max (attenuation above air) for a bar
NAN_RUN_MAX = 2         # longest NaN run in a profile that is interpolated
SHORT_RAMP_DCHI2 = 4.0  # misfit allowance (noise variances) when choosing the ramp length


PLATEAU_PX = 40         # inward reach (px) of the local plateau that sets a side's window
PLATEAU_DROP = 0.1      # ...extended while the boxcar stays within this * a_max of the ramp line
EDGE_UNSURE_PX = 2.0    # [0.2, 0.6] vs [0.1, 0.4] window edges differing more: uncertain


def _ramp_line(a, s, lv, f_lo, f_hi):
    """Line fitted to the raw ramp samples between f_lo*lv and f_hi*lv (None if < 3)."""
    n = len(a)
    above_lo, above_hi = np.flatnonzero(s >= f_lo * lv), np.flatnonzero(s >= f_hi * lv)
    if above_lo.size == 0 or above_hi.size == 0:
        return None
    idx = np.arange(above_lo[0], above_hi[0])
    if idx.size < 3:
        return None
    line = np.polyfit(idx, a[idx], 1)
    if line[0] <= 0:
        return None
    x2, x6 = (f_lo * lv - line[1]) / line[0], (f_hi * lv - line[1]) / line[0]
    idx2 = np.arange(max(int(np.ceil(x2)), 0), min(int(np.floor(x6)), n - 1) + 1)
    if idx2.size < 3:
        return None
    line = np.polyfit(idx2, a[idx2], 1)
    return line if line[0] > 0 else None


def _left_edge_info(a, amax):
    """(edge, uncertain) for the outer ramp of attenuation a from the left; see _left_edge."""
    nan = float("nan")
    if np.mean(a[:3]) > END_TOUCH_FRAC * amax:
        return nan, False                                # bar reaches the detector end
    s = np.convolve(a, np.ones(SMOOTH_PX) / SMOOTH_PX, mode="same")
    above1 = np.flatnonzero(s >= 0.1 * amax)
    if above1.size == 0:
        return nan, False
    # local plateau: a real bar view can sit well below the global a_max next to one edge
    # (shoulder), which would put a global-level window on the shoulder, not the ramp
    k1 = int(above1[0])
    lv = float(np.max(s[k1:k1 + PLATEAU_PX + 1]))
    line = _ramp_line(a, s, lv, 0.2, 0.6)
    if line is not None:
        # a ramp longer than 40 px (diagonal view) still follows the fitted line beyond
        # the reach: raise the level to the max before s leaves the line (the knee)
        seg = s[k1:]
        off = np.flatnonzero(seg < np.polyval(line, np.arange(k1, len(s))) - PLATEAU_DROP * amax)
        knee = int(off[0]) if off.size else len(seg)
        if knee > 0 and np.max(seg[:knee]) > lv:
            lv = float(np.max(seg[:knee]))
            line = _ramp_line(a, s, lv, 0.2, 0.6)
    if line is None:                                     # step or short ramp
        above2 = np.flatnonzero(s >= 0.2 * lv)
        if above2.size == 0:
            return nan, False
        k0 = max(int(above2[0]) - SMOOTH_PX, 0)
        hit = np.flatnonzero(a[k0:] >= 0.5 * lv)
        if hit.size == 0 or k0 + hit[0] == 0:
            return nan, False
        return _short_ramp_edge(a, lv, k0 + int(hit[0])), False
    x0 = float(-line[1] / line[0])
    if x0 < 0:
        return nan, False                                # edge beyond the detector end
    alt = _ramp_line(a, s, lv, 0.1, 0.4)
    unsure = alt is not None and abs(-alt[1] / alt[0] - x0) > EDGE_UNSURE_PX
    return x0, bool(unsure)


def _left_edge(a, amax):
    """Zero crossing (index units) of the outer ramp of attenuation a from the left.

    a is air-corrected (air = 0). The window levels come from the LOCAL plateau p_side
    (max of a 7-px boxcar copy within 40 px inward of its first crossing of 0.1 a_max;
    raised to the max before the knee where the boxcar falls 0.1 a_max below the fitted
    ramp line, for a ramp longer than 40 px as in a diagonal view). The ramp window is located on the boxcar copy (first crossings of 0.2 and 0.6 p_side),
    a line is fitted to the RAW samples in that window, the window is re-set to where
    that line lies in [0.2, 0.6] p_side and the raw samples are fitted again; the edge is
    the line's zero crossing. A ramp with fewer than 3 samples in that window (near
    face-on) goes to _short_ramp_edge. _left_edge_info also flags the edge as uncertain
    if a [0.1, 0.4] p_side window moves it by more than 2 px.
    """
    return _left_edge_info(a, amax)[0]


def _short_ramp_edge(a, amax, k):
    """Start of a short ramp (step to ~8 px) whose half-level crossing is near sample k.

    Model: a = a_max*clip((x - e)/R, 0, 1); the detector pixel integrates the
    TRANSMISSION exp(-a) over its unit width (a partly covered pixel is a mix of air and
    bar intensity). In q = (1 - T)/(1 - T_bar) the area of the samples in k-6..k+6 fixes
    e for each R; R is then fitted to the raw samples on a grid (0..8 px). This removes
    the sub-pixel bias of a two-sample interpolation at a face-on step."""
    lo, hi = max(k - 6, 0), min(k + 6, len(a) - 1)
    idx = np.arange(lo, hi + 1, dtype=float)
    plateau = a[k + 3:k + 11]                           # local bar level beyond the step
    if plateau.size >= 3 and np.median(plateau) > 0.5 * amax:
        amax = float(np.median(plateau))
    tb = np.exp(-amax)
    y = (1.0 - np.exp(-a[lo:hi + 1])) / (1.0 - tb)
    kappa = 1.0 / (1.0 - tb) - 1.0 / amax               # mean of q over the ramp
    R = np.arange(0.0, 8.0001, 0.02)[:, None]
    e = (hi + 0.5) - np.sum(y) - R * (1.0 - kappa)
    Rs = np.maximum(R, 1e-9)

    def Q(x):                                           # integral of q from -inf to x
        u = x - e
        ramp = (u - Rs / amax * (1.0 - np.exp(-amax * u / Rs))) / (1.0 - tb)
        return np.where(u <= 0, 0.0, np.where(u >= R, R * kappa + (u - R), ramp))

    with np.errstate(over="ignore", invalid="ignore"):
        model = Q(idx + 0.5) - Q(idx - 0.5)
    sse = np.sum((model - y) ** 2, axis=1)
    # a ramp shorter than a pixel is not resolved (every R < 1 px fits equally well) and
    # noise favours R > 0 (R >= 0 bound): take the shortest R whose misfit is within
    # SHORT_RAMP_DCHI2 noise variances of the best one (variance from the residual)
    tol = sse.min() * (1.0 + SHORT_RAMP_DCHI2 / max(len(y) - 2, 1)) + 1e-12
    j = int(np.flatnonzero(sse <= tol)[0])
    x0 = float(e[j, 0])
    return x0 if x0 >= 0 else float("nan")


def _fill_nan(p):
    """Linearly interpolate NaN runs of <= NAN_RUN_MAX samples (with a warning).

    Returns None if a longer NaN run (or an all-NaN profile) remains."""
    bad = ~np.isfinite(p)
    if not bad.any():
        return p
    if bad.all():
        warnings.warn("profile is all NaN")
        return None
    runs, k = [], 0
    while k < len(p):
        if bad[k]:
            j = k
            while j + 1 < len(p) and bad[j + 1]:
                j += 1
            runs.append(j - k + 1)
            k = j + 1
        else:
            k += 1
    if max(runs) > NAN_RUN_MAX:
        warnings.warn(f"profile has a NaN run of {max(runs)} samples; edges not measured")
        return None
    warnings.warn(f"interpolated {int(bad.sum())} isolated NaN profile sample(s)")
    x = np.arange(len(p))
    q = p.copy()
    q[bad] = np.interp(x[bad], x[~bad], p[~bad])
    return q


def bar_edges_info(profile):
    """Silhouette edges plus diagnostics; see bar_edges.

    Returns a dict with left, right (px, NaN if not measured), air_T (transmission of
    the air baseline that was removed), amax (bar attenuation above air), flag
    ("" or "no bar contrast" or "NaN profile") and uncertain_left / uncertain_right
    (True if a [0.1, 0.4] instead of [0.2, 0.6] plateau window moves that edge > 2 px).
    """
    nan = float("nan")
    out = {"left": nan, "right": nan, "air_T": nan, "amax": nan, "flag": "",
           "uncertain_left": False, "uncertain_right": False}
    p = _fill_nan(np.asarray(profile, float))
    if p is None:
        out["flag"] = "NaN profile"
        return out
    a = -np.log(np.clip(p, 1e-6, None))
    lo, hi = np.percentile(a, 5), np.percentile(a, 95)
    # first air estimate (samples near the floor of a), then refined from the samples
    # clearly outside the measured edges until it settles
    air = float(np.median(a[a <= lo + 0.1 * (hi - lo)]))
    x = np.arange(len(p))
    for _ in range(6):
        used = air
        ab = a - air
        amax = float(np.percentile(ab, 95))
        if not amax > MIN_CONTRAST:
            out.update(air_T=float(np.exp(-air)), amax=amax, flag="no bar contrast")
            return out
        left, unsure_l = _left_edge_info(ab, amax)
        r, unsure_r = _left_edge_info(ab[::-1], amax)
        right = nan if np.isnan(r) else float(len(p) - 1 - r)
        outer = np.zeros(len(p), bool)
        if np.isfinite(left):
            outer |= x < left - 1
        if np.isfinite(right):
            outer |= x > right + 1
        if outer.sum() < 3:
            break
        new = float(np.median(a[outer]))
        if abs(new - air) < 1e-4:
            break
        air = new
    out.update(left=left, right=right, air_T=float(np.exp(-used)), amax=amax,
               uncertain_left=unsure_l, uncertain_right=unsure_r)
    return out


def bar_edges(profile, level=None):
    """Silhouette (left, right) edges in pixel index units, by ramp extrapolation.

    Works in attenuation a = -ln(T) = mu*L; L is piecewise linear in x for a polygon, so
    the outer ramp of a is linear and its zero crossing is the true silhouette edge for
    any mu. The air level of a (median of the samples outside the bar) is subtracted
    first, so a global brightness drift or a stale flat does not move the edges. Per side
    the ramp window ([0.2, 0.6] of the local plateau next to that edge, see _left_edge) is
    found on a smoothed copy and a line is fitted to the raw samples (robust to Poisson noise);
    a near face-on step edge is fitted with a pixel-integrated short-ramp model. An
    edge is NaN if the outermost detector samples on that side already have a > 0.05*a_max (bar reaches
    the detector end), if the extrapolated edge lies outside the detector, if a_max is
    below 0.05 (no bar contrast) or if the profile has a NaN run longer than 2 samples
    (isolated NaN samples are interpolated with a warning). `level` is accepted for
    compatibility and ignored.
    """
    i = bar_edges_info(profile)
    return i["left"], i["right"]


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
    return fit_orientation_detail(widths_px, m)["phi"]


def fit_orientation_detail(widths_px, m=M_DEFAULT):
    """Orientation fit with diagnostics.

    Returns a dict: phi (deg, best fit), rms_px (fit RMS), phi2 (deg, the second-lowest
    local cost minimum more than 3 deg from phi, or None), cost_ratio (cost at phi2 /
    cost at phi; inf for a perfect fit) and ambiguous (cost_ratio <= 2 or rms_px > 2).
    """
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
    phi = float((grid[k] + off * step) % 180.0)
    rms = float(np.sqrt(max(y1, 0.0) / len(w)))
    # second minimum: lowest local minimum (circular, period 180) more than 3 deg away
    loc = np.flatnonzero((cost <= np.roll(cost, 1)) & (cost <= np.roll(cost, -1)))
    dist = np.abs((grid[loc] - grid[k] + 90.0) % 180.0 - 90.0)
    loc = loc[dist > 3.0]
    phi2, ratio = None, float("inf")
    if loc.size:
        k2 = int(loc[np.argmin(cost[loc])])
        phi2 = float(grid[k2])
        ratio = float(cost[k2] / y1) if y1 > 0 else float("inf")
    return {"phi": phi, "rms_px": rms, "phi2": phi2, "cost_ratio": ratio,
            "ambiguous": bool(ratio <= 2.0 or rms > 2.0)}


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
    print(f"moved axis: {ax}  (cross-correlation shift {sh[ax]:+.3f} px)")
    ea = bar_edges(horiz_profile(ta, a.band, ax))
    eb = bar_edges(horiz_profile(tb, a.band, ax))
    print(f"edges a: {_fmt(ea[0], '.2f')} {_fmt(ea[1], '.2f')}  "
          f"b: {_fmt(eb[0], '.2f')} {_fmt(eb[1], '.2f')}")
    if not np.all(np.isfinite(ea + eb)):
        print("WARNING: a bar edge is truncated or not found in one image; M NOT given. "
              "Repeat ct_ystep with the bar near face-on (narrowest view) and inside the field.")
        return 1
    shift = 0.5 * ((eb[0] - ea[0]) + (eb[1] - ea[1]))
    m = m_from_shift(shift, a.dys)
    sign = int(np.sign(shift) * np.sign(a.dys))
    print(f"edge shift: {shift:+.3f} px (left {eb[0] - ea[0]:+.3f}, right {eb[1] - ea[1]:+.3f})")
    print(f"M = {m:.3f}")
    print(f"use: centre --horiz-axis {ax} --ys-sign {sign:+d} --m {m:.3f}")
    return 0


def _fmt(x, spec):
    return "TRUNC" if np.isnan(x) else format(x, spec)


def _cmd_centre(a):
    angles, paths = [], []
    for s in a.img:
        ang, p = s.split(":", 1)
        angles.append(float(ang))
        paths.append(p)
    scale = a.m / DET_PX_MM
    w_lo = BAR_B_MM * scale * 0.95                       # 156.6 px at M 7.9, -5 %
    w_hi = np.hypot(BAR_A_MM, BAR_B_MM) * scale * 1.05   # 240.4 px at M 7.9, +5 %
    print(f"{'angle':>6} {'left':>8} {'right':>8} {'centre':>8} {'width_um':>9} "
          f"{'marg_L':>7} {'marg_R':>7} {'air_T':>6}  status")
    centres, widths, any_fail, mL, mR, any_unsure = {}, {}, False, [], [], False
    for ang, p in zip(angles, paths):
        info = bar_edges_info(horiz_profile(_T(p, a), a.band, a.horiz_axis))
        left, right = info["left"], info["right"]
        lm, rm = fov_margins(left, right)
        mL.append(lm)
        mR.append(rm)
        ok = margins_ok(left, right)
        any_fail |= not ok
        centre, width = (left + right) / 2, right - left
        centres[ang], widths[ang] = centre, width
        status = "OK" if ok else "FAIL"
        sides = [s for s, k in (("L", "uncertain_left"), ("R", "uncertain_right")) if info[k]]
        if sides:
            status += f" EDGE?({''.join(sides)})"
            any_unsure = True
        if info["flag"]:
            status += f" ({info['flag'].upper()})"
        elif np.isfinite(width) and not w_lo <= width <= w_hi:
            status += f" SUSPECT width {width:.1f} px outside [{w_lo:.1f}, {w_hi:.1f}]"
        print(f"{ang:6.1f} {_fmt(left, '.2f'):>8} {_fmt(right, '.2f'):>8} "
              f"{_fmt(centre, '.2f'):>8} {_fmt(width * px_um(a.m), '.0f'):>9} "
              f"{_fmt(lm if not np.isnan(left) else np.nan, '.1f'):>7} "
              f"{_fmt(rm if not np.isnan(right) else np.nan, '.1f'):>7} "
              f"{_fmt(info['air_T'], '.3f'):>6}  {status}")
    print("air_T = transmission of the air outside the bar (should be ~1.000; "
          "far from 1 means a stale flat or a beam drift, the edges are corrected for it)")
    print("widths may read up to ~5 % large from beam hardening (safe side)")
    if any_unsure:
        print("EDGE?(L/R) = that edge moves > 2 px between a [0.2, 0.6] and a [0.1, 0.4] "
              "ramp window (curved ramp or shoulder); the number is printed but check it")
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
    print(f"  a = screw sideways at tzs 0: bar centre {o['s_a_um']:+.1f} um toward higher "
          f"column; move it {-o['s_a_um']:+.1f} um (screw direction: confirm once with a "
          f"test move)")
    print(f"  b = screw sideways at tzs 90: bar centre {o['s_b_um']:+.1f} um toward higher "
          f"column; move it {-o['s_b_um']:+.1f} um (sign depends on the rotation sense: "
          f"confirm once)")
    print(f"axis: {o['axis_px']:.2f} px (a/b mismatch {o['axis_mismatch_px']:+.2f} px)")
    ys = ys_correction_mm(o["axis_px"], a.m, a.ys_sign)
    print(f"ys move: {ys:+.4f} mm  (axis to 127.5 px)  ->  umvr ys {ys:+.4f}")
    d = (min(mR) - min(mL)) / 2.0
    ys_eq = a.ys_sign * d * DET_PX_MM / a.m
    print(f"equal worst margins (min marg_L {min(mL):.1f}, min marg_R {min(mR):.1f} px over "
          f"these views; use the widest-angle views): shift {d:+.1f} px  ->  "
          f"umvr ys {ys_eq:+.4f}")
    mod = {round(t % 180.0, 6) for t in angles}
    if len(mod) >= 3 and any(not np.isclose(t % 90.0, 0.0) for t in mod):
        try:
            f = fit_orientation_detail(widths, a.m)
        except ValueError as e:
            print(f"phi unavailable: {e}")
        else:
            phi = f["phi"]
            p2 = "none" if f["phi2"] is None else f"{f['phi2']:.2f} deg"
            print(f"phi: {phi:.2f} deg (fit RMS {f['rms_px']:.2f} px; second minimum {p2}, "
                  f"cost ratio {f['cost_ratio']:.2f})")
            if f["ambiguous"] and f["phi2"] is not None:
                both = sorted(widest_angles(phi) + widest_angles(f["phi2"]))
                print("orientation AMBIGUOUS (second minimum within a factor 2 or RMS > 2 px; "
                      "corner chamfer?): image all 8 angles")
                print("widest angles (all 8): " + ", ".join(f"{x:.2f}" for x in both))
            else:
                if f["ambiguous"]:
                    print("WARNING: fit RMS > 2 px, check the widths before trusting phi")
                print("widest angles: " + ", ".join(f"{x:.2f}" for x in widest_angles(phi)))
    else:
        print("phi needs the 45 deg views (>= 3 distinct angles mod 180, not all multiples of 90)")
    return 1 if any_fail else 0


def _face(path, a):
    return face_edge(horiz_profile(_T(path, a), a.hband, 1 - a.horiz_axis))


def _cmd_face(a):
    f = _face(a.img, a)
    print(f"face at vertical px {f:.2f}; zs equivalent {f * DET_PX_MM / a.m:.4f} mm (M = {a.m})")
    print(f"face is ({f:.2f} - 127.5) px = {(f - 127.5) * DET_PX_MM / a.m:+.4f} mm from the "
          f"centre row; the zs sign (which way a + zs move takes the face) comes from the "
          f"zscale test")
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
