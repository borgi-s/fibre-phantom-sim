"""Sanity check of the prism path lengths (central, edge and corner views, V0) against the mask by ray marching."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bh_geom as G  # noqa: E402

ROOT = os.environ.get("ROD261113_ROOT", os.getcwd())
mask = np.load(os.path.join(ROOT, "recon", "V0_r8_wall", "mask_pass2.npy"))
print("mask", mask.shape, mask.dtype, "area mm2", mask.sum() * 25e-6)
nrm, h, verts = G.polygon_from_mask(mask)
print("n edges", len(h))
print("verts", np.round(verts, 3).tolist())
n = mask.shape[0]
c = (np.arange(n) - (n - 1) / 2.0) * 0.005


def march(S, P, d_up, length, dz=0.005):
    zs = np.arange(d_up + dz / 2, d_up + length, dz)
    R = P - S
    sec = np.linalg.norm(R) / R[2]
    t = (zs - S[2]) / R[2]
    X = S[0] + t * R[0]
    Y = S[1] + t * R[1]
    jx = np.round(X / 0.005 + (n - 1) / 2.0).astype(int)
    jy = np.round(Y / 0.005 + (n - 1) / 2.0).astype(int)
    ok = (jx >= 0) & (jx < n) & (jy >= 0) & (jy < n)
    inside = np.zeros(zs.size, bool)
    inside[ok] = mask[jy[ok], jx[ok]] > 0
    return inside.sum() * dz * sec


rng = np.random.default_rng(1)
for iz, iy in ((10, 10), (10, 20), (0, 0), (12, 9), (20, 13)):
    S, P = G.view_geom(iz, iy)
    L, zlo, zhi, ein, eout = G.path_lengths(S, P, nrm, h, -16.63, 30.0)
    print(f"view iz {iz} iy {iy}: angle centre {G.ray_angle_deg(S, P)[128, 128]:.2f} deg, L centre {L[128, 128]:.3f}, "
          f"L max {L.max():.2f}, frac L>0 {np.mean(L > 0):.3f}, frac end-exit {np.mean(eout & (L > 0)):.3f}")
    errs = []
    for _ in range(40):
        i, j = rng.integers(0, 256, 2)
        errs.append(L[i, j] - march(S, P[i, j], -16.63, 30.0))
    errs = np.array(errs)
    print("   march check: max |dL| mm", np.abs(errs).max().round(4), "median", np.median(np.abs(errs)).round(4))
