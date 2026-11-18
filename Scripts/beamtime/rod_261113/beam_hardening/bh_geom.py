"""Exact ray / prism path lengths for the run-3 bar (shared by the beam-hardening scripts).

Sample frame (mm): origin on the beam axis at the in-focus plane, X = lab z (detector cols), Y = lab y
(detector rows), Z = beam depth (+ towards the detector). View k = iz*21 + iy, ky = iy-10, kz = iz-10:
source S = (-sz, -sy, -SOD), detector centre D = (zd - sz, yd - sy, SDD - SOD), sz = 2 kz, sy = 2 ky,
zd = 19 kz, yd = 19 ky; pixel (row i, col j) = D + (j - 127.5) p X + (i - 127.5) p Y.
Bar = convex polygon (from the 5 um mask_pass2 outline) extruded from d_up to d_up + length.
"""
import numpy as np
from scipy.spatial import ConvexHull

PX = 0.055
NDET = 256
SDD = 1124.46
MAG = 9.5
SOD = SDD / MAG
D_UP = {"V0": -16.63, "V1": -12.92, "V2": -9.21, "V3": -5.5}
EXP = {"V0": 120.0, "V1": 90.0, "V2": 90.0, "V3": 90.0}
GFAC = {"V0": 0.99849, "V1": 0.99737, "V2": 1.00008, "V3": 1.00213}


def polygon_from_mask(mask, vox=0.005):
    """Half-planes n . (X, Y) <= h of the convex hull of the mask pixels (pixel corners), rows = Y, cols = X."""
    n = mask.shape[0]
    c = (np.arange(n) - (n - 1) / 2.0) * vox
    yy, xx = np.nonzero(mask > 0)
    pts = []
    for dx in (-0.5, 0.5):
        for dy in (-0.5, 0.5):
            pts.append(np.stack([c[xx] + dx * vox, c[yy] + dy * vox], 1))
    pts = np.concatenate(pts)
    hull = ConvexHull(pts)
    eq = hull.equations  # a x + b y + c <= 0 inside, (a, b) unit outward normal
    nrm, h = eq[:, :2], -eq[:, 2]
    verts = pts[hull.vertices]
    return nrm, h, verts


def view_geom(iz, iy):
    ky, kz = iy - 10, iz - 10
    sz, sy = 2.0 * kz, 2.0 * ky
    S = np.array([-sz, -sy, -SOD])
    D = np.array([19.0 * kz - sz, 19.0 * ky - sy, SDD - SOD])
    jj = (np.arange(NDET) - 127.5) * PX
    P = np.empty((NDET, NDET, 3))
    P[..., 0] = D[0] + jj[None, :]
    P[..., 1] = D[1] + jj[:, None]
    P[..., 2] = D[2]
    return S, P


def path_lengths(S, P, nrm, h, d_up, length, offset=0.0, tilt=(0.0, 0.0), shift=(0.0, 0.0)):
    """L (rows, cols) through the prism; offset > 0 dilates the cross-section by offset mm (all edges).
    tilt = (dX/dZ, dY/dZ) of the bar axis (rad), shift = lateral (X, Y) offset of the cross-section (mm), so the
    cross-section centre at depth Z is shift + tilt * Z.
    Also returns zlo, zhi (depth interval inside) and flags for end-face entry / exit."""
    R = P - S
    u = R[..., :2] / R[..., 2:3]  # dX/dZ, dY/dZ
    sec = np.linalg.norm(R, axis=-1) / R[..., 2]
    zlo = np.full(P.shape[:2], d_up, float)
    zhi = np.full(P.shape[:2], d_up + length, float)
    S_xy = S[:2]
    tl = np.asarray(tilt, float)
    sh = np.asarray(shift, float)
    for k in range(len(h)):
        nu = u @ nrm[k]
        a = nu - nrm[k] @ tl  # n.(S + (Z - S_z) u - shift - tilt Z) <= h + offset
        rhs = h[k] + offset + nrm[k] @ sh - nrm[k] @ S_xy + S[2] * nu
        with np.errstate(divide="ignore", invalid="ignore"):
            zb = rhs / a
        pos = a > 1e-15
        neg = a < -1e-15
        zhi = np.where(pos, np.minimum(zhi, zb), zhi)
        zlo = np.where(neg, np.maximum(zlo, zb), zlo)
        par = ~(pos | neg)
        if par.any():
            zhi = np.where(par & (rhs < 0), -np.inf, zhi)
    L = np.clip(zhi - zlo, 0, None) * sec
    end_in = np.isclose(zlo, d_up)
    end_out = np.isclose(zhi, d_up + length)
    return L, zlo, zhi, end_in, end_out


def x_at(S, P, z):
    R = P - S
    t = (z - S[2]) / R[..., 2]
    return S[0] + t * R[..., 0], S[1] + t * R[..., 1]


def ray_angle_deg(S, P):
    R = P - S
    return np.degrees(np.arctan(np.hypot(R[..., 0], R[..., 1]) / R[..., 2]))
