"""Centring geometry for the V0..V3 glass-fibre bar CT alignment helper."""
import numpy as np

from synth import BAR_A_MM, BAR_B_MM, DET_PX_MM, N_PX  # noqa: F401  (re-exported constants)

M_DEFAULT = 7.9
DITHER_PX = 2.0
EDGE_TARGET_PX = 2.0
END_TOUCH_FRAC = 0.05


def px_um(m=M_DEFAULT):
    """Effective pixel size at the sample in um."""
    return DET_PX_MM * 1000.0 / m


def bar_edges(profile, level=None):
    """Sub-pixel (left, right) crossings of the half level; NaN if truncated."""
    p = np.asarray(profile, float)
    pmin = np.percentile(p, 5)
    if level is None:
        level = (1.0 + pmin) / 2.0
    # an end sample that is visibly attenuated means the bar reaches the detector end
    touch = 1.0 - END_TOUCH_FRAC * (1.0 - pmin)
    below = np.flatnonzero(p < level)
    if below.size == 0:
        return float("nan"), float("nan")
    i, j = below[0], below[-1]
    if i == 0 or p[0] < touch:
        left = float("nan")
    else:
        left = (i - 1) + (p[i - 1] - level) / (p[i - 1] - p[i])
    if j == len(p) - 1 or p[-1] < touch:
        right = float("nan")
    else:
        right = j + (level - p[j]) / (p[j + 1] - p[j])
    return float(left), float(right)


def concentric_offsets(centres):
    """Centring offsets from bar centres (px) at theta = 0, 90, 180, 270."""
    c = {round(float(k) % 360.0, 6): float(v) for k, v in centres.items()}
    c0, c90, c180, c270 = c[0.0], c[90.0], c[180.0], c[270.0]
    s_a, s_b = (c0 - c180) / 2.0, (c90 - c270) / 2.0
    ax_a, ax_b = (c0 + c180) / 2.0, (c90 + c270) / 2.0
    return {
        "s_a_px": s_a, "s_b_px": s_b,
        "axis_px": (ax_a + ax_b) / 2.0, "axis_mismatch_px": ax_a - ax_b,
        "s_a_um": s_a * px_um(), "s_b_um": s_b * px_um(),
    }


def ys_correction_mm(axis_px, m=M_DEFAULT, ys_sign=+1, target_px=127.5):
    """ys move (mm) that puts the rotation axis on target_px."""
    return ys_sign * (target_px - axis_px) * DET_PX_MM / m


def bar_width_model(theta_deg, phi_deg, a_mm=BAR_A_MM, b_mm=BAR_B_MM):
    """Projected bar width (mm) at rotation theta for orientation phi."""
    al = np.deg2rad(np.asarray(theta_deg, float) - phi_deg)
    return a_mm * np.abs(np.cos(al)) + b_mm * np.abs(np.sin(al))


def _plateau_mm(theta_deg, phi_deg):
    """Width (mm) of the flat top of the chord profile (trapezoid) at rotation theta."""
    al = np.deg2rad(np.asarray(theta_deg, float) - phi_deg)
    return np.abs(BAR_A_MM * np.abs(np.cos(al)) - BAR_B_MM * np.abs(np.sin(al)))


MU_DEFAULT = 1.2  # attenuation (1/mm) assumed by the width model; see _fit_cost


def _fit_cost(th, w, phi, scale, mu):
    """Squared residual of the half-level width model for one phi.

    The chord profile is a trapezoid (flat-top width P, projected width W, peak chord
    cmax). The half level (between air and the peak transmission exp(-mu*cmax)) is
    reached at chord c_half = -ln((1 + exp(-mu*cmax))/2)/mu, i.e. the fraction
    c_half/cmax of the way up each ramp, so the measured width is
    W - (c_half/cmax)*(W - P).
    """
    al = np.deg2rad(th - phi)
    ca, sa = np.abs(np.cos(al)), np.abs(np.sin(al))
    full = (BAR_A_MM * ca + BAR_B_MM * sa) * scale
    ramp = full - np.abs(BAR_A_MM * ca - BAR_B_MM * sa) * scale
    cmax = np.minimum(BAR_B_MM / np.maximum(ca, 1e-9), BAR_A_MM / np.maximum(sa, 1e-9))
    f = np.minimum(-np.log((1.0 + np.exp(-mu * cmax)) / 2.0) / mu / cmax, 1.0)
    return float(np.sum((full - f * ramp - w) ** 2))


def fit_orientation(widths_px, m=M_DEFAULT, mu_per_mm=MU_DEFAULT):
    """Bar orientation phi in [0, 180) (deg) from measured widths (px) per angle."""
    th = np.array(list(widths_px.keys()), float)
    w = np.array(list(widths_px.values()), float)
    mod = np.round(th % 180.0, 6)
    if len(np.unique(mod)) < 3:
        raise ValueError("need at least 3 distinct angles mod 180")
    if np.all(np.isclose(mod % 90.0, 0.0) | np.isclose(mod % 90.0, 90.0)):
        raise ValueError("angles that are all multiples of 90 cannot fix the orientation")
    scale = m / DET_PX_MM
    step = 0.05
    grid = np.arange(0.0, 180.0, step)
    cost = np.array([_fit_cost(th, w, g, scale, mu_per_mm) for g in grid])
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
