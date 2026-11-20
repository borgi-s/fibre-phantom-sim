"""Synthetic radiographs of the rotating glass-fibre bar (test helper).

Geometry and sign convention (fixed here, used by ct_centring tests):
the bar cross-section is a rectangle a x b (a along the bar-frame x axis).
At rotation angle theta the rectangle is rotated by (theta - phi) about the
bar centre, so phi is the theta at which side a is horizontal (across the
beam). The bar centre sits at horizontal position (across the beam, mm,
+ = increasing profile index) off_a*cos(theta) + off_b*sin(theta) relative to
the rotation axis. off_a is therefore the centre offset that is horizontal at
theta = 0 and off_b the one that is horizontal at theta = 90. Parallel beam.
"""
import numpy as np

from ct_centring import BAR_A_MM, BAR_B_MM, DET_PX_MM, N_PX

SUB = 4


def _chord(h, alpha, a, b, chamfer=0.0):
    """Chord length (mm) along the beam at horizontal offset h from the bar centre.

    chamfer > 0 cuts the corner (+a/2, -b/2) with a 45 deg cut of leg `chamfer` mm."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    # bar-frame coords of point (h, v): x = h*ca + v*sa, y = -h*sa + v*ca
    lo = np.full_like(h, -np.inf)
    hi = np.full_like(h, np.inf)
    for c0, c1, half in ((h * ca, sa, a / 2), (-h * sa, ca, b / 2)):
        if abs(c1) < 1e-12:
            bad = np.abs(c0) > half
            lo = np.where(bad, np.inf, lo)
            hi = np.where(bad, -np.inf, hi)
        else:
            t1, t2 = (-half - c0) / c1, (half - c0) / c1
            lo = np.maximum(lo, np.minimum(t1, t2))
            hi = np.minimum(hi, np.maximum(t1, t2))
    if chamfer > 0:
        # half-plane x - y <= a/2 + b/2 - chamfer, i.e. c0 + c1*v <= d
        c0, c1, d = h * (ca + sa), sa - ca, a / 2 + b / 2 - chamfer
        if abs(c1) < 1e-12:
            bad = c0 > d
            lo = np.where(bad, np.inf, lo)
            hi = np.where(bad, -np.inf, hi)
        elif c1 > 0:
            hi = np.minimum(hi, (d - c0) / c1)
        else:
            lo = np.maximum(lo, (d - c0) / c1)
    return np.clip(hi - lo, 0.0, None)


def bar_profile(theta_deg, phi_deg, off_a_mm, off_b_mm, axis_px=127.5, m=7.9,
                mu_per_mm=1.2, fringe=0.0, chamfer_mm=0.0):
    """256 transmission values; exact chord averaged over 4 sub-pixels per pixel.

    chamfer_mm > 0 cuts one corner of the bar (leg length in mm, see _chord)."""
    th = np.deg2rad(theta_deg)
    alpha = th - np.deg2rad(phi_deg)
    centre_mm = off_a_mm * np.cos(th) + off_b_mm * np.sin(th)
    px_mm = DET_PX_MM / m
    sub_pos = (np.arange(N_PX * SUB) + 0.5) / SUB - 0.5
    h = (sub_pos - axis_px) * px_mm - centre_mm
    chord = _chord(h, alpha, BAR_A_MM, BAR_B_MM, chamfer_mm).reshape(N_PX, SUB)
    t = np.exp(-mu_per_mm * chord).mean(axis=1)
    if fringe:
        inside = (chord > 0).any(axis=1)
        near = inside.copy()
        near[1:] |= inside[:-1]
        near[:-1] |= inside[1:]
        t = t + fringe * (near & ~inside)
    return t
