"""Fibre tilt from the reconstructed side cuts (yz_mid, xz_mid) by a 2D structure tensor.

The fibre direction is the eigenvector of the smallest eigenvalue of the gradient structure
tensor, averaged over the cube (support range zr along the beam, nonzero lateral pixels,
10 px margin). Angle is measured from the beam axis; tilt_total from the two projected angles.
usage: side_cut_tilt.py <run dir> [<run dir> ...]
"""
import json
import sys

import numpy as np
from scipy import ndimage as ndi


def cut_angle(img, sig=1.5, rho=6.0):
    a = img.astype(np.float64)
    gb, gl = ndi.sobel(ndi.gaussian_filter(a, sig), 0), ndi.sobel(ndi.gaussian_filter(a, sig), 1)
    Jbb, Jll, Jbl = (ndi.gaussian_filter(g, rho) for g in (gb * gb, gl * gl, gb * gl))
    m = np.zeros(a.shape, bool)
    m[10:-10, 10:-10] = True
    lat = np.abs(a).sum(axis=0) > 0
    m &= lat[None, :]
    m &= ndi.binary_erosion(lat, iterations=10)[None, :]
    J = np.array([[Jbb[m].sum(), Jbl[m].sum()], [Jbl[m].sum(), Jll[m].sum()]])
    w, v = np.linalg.eigh(J)
    d = v[:, 0]  # smallest eigenvalue: along the fibres (beam, lateral)
    if d[0] < 0:
        d = -d
    coh = (w[1] - w[0]) / (w[1] + w[0])
    return float(np.degrees(np.arctan2(d[1], d[0]))), float(coh)


for rd in sys.argv[1:]:
    s = np.load(f"{rd}/slices.npz")
    j = json.load(open(f"{rd}/summary.json", encoding="utf-8"))
    z0, z1 = j["zr"]
    ay, cy = cut_angle(s["yz_mid"][z0:z1])  # beam vs sample y
    az, cz = cut_angle(s["xz_mid"][z0:z1])  # beam vs sample z
    tot = float(np.degrees(np.arctan(np.hypot(np.tan(np.radians(ay)), np.tan(np.radians(az))))))
    print(f"{rd}: tilt_y {ay:+.1f} deg (coh {cy:.2f}), tilt_z {az:+.1f} deg (coh {cz:.2f}), total {tot:.1f} deg")
