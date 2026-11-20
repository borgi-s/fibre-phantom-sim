"""Centring geometry for the V0..V3 glass-fibre bar CT alignment helper."""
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
