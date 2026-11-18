"""Per-volume single vs joint (full data): 3D fibre-band registration, corr, std ratio, by-depth lateral shift;
plus bar-outline (mask) centroid per volume in the shared bar frame. Usage: python -I r13_volume_registration.py results OUT.json"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

R, OUT = sys.argv[1:3]
SINGLE = {"V0": "V0_r10_bg17", "V1": "V1_r9_best", "V2": "V2_r9_best", "V3": "V3_r9_best"}


def band(v, lo=1.0, hi=6.0):
    return ndi.gaussian_filter(v, (0, lo, lo)) - ndi.gaussian_filter(v, (0, hi, hi))


def subpix_peak(X):
    i = np.array(np.unravel_index(np.argmax(X), X.shape))
    sh = []
    for ax, n in enumerate(X.shape):
        im = i.copy(); ip = i.copy()
        im[ax] = (i[ax] - 1) % n; ip[ax] = (i[ax] + 1) % n
        y0, ym, yp = X[tuple(i)], X[tuple(im)], X[tuple(ip)]
        den = ym - 2 * y0 + yp
        v = i[ax] + (0.5 * (ym - yp) / den if den != 0 else 0.0)
        sh.append(round(float(v - n if v > n / 2 else v), 3))
    return sh


out = {}
for v, srun in SINGLE.items():
    s = np.load(os.path.join(R, srun, "recon.npy")).astype(np.float32)
    j = np.load(os.path.join(R, "J4_f10", f"slab_{v}.npy")).astype(np.float32)
    ms = np.load(os.path.join(R, srun, "mask_pass2.npy")).astype(bool)
    mj = np.load(os.path.join(R, "J4_f10", v, "mask_pass2.npy")).astype(bool)
    core = ndi.binary_erosion(ms & mj, iterations=12)
    nz = s.shape[0]
    k0, k1 = int(0.15 * nz), int(0.85 * nz)
    a, b = band(s), band(j)
    A, B = a[k0:k1][:, core], b[k0:k1][:, core]
    cy, cx = [int(round(q)) for q in ndi.center_of_mass(core)]
    h = 10
    while core[cy - h - 1:cy + h + 1, cx - h - 1:cx + h + 1].all() and h < 170:
        h += 1
    Ab = a[:, cy - h:cy + h, cx - h:cx + h]; Bb = b[:, cy - h:cy + h, cx - h:cx + h]
    Ab = Ab - Ab.mean(); Bb = Bb - Bb.mean()
    X = np.fft.ifftn(np.fft.fftn(Ab) * np.conj(np.fft.fftn(Bb))).real
    pd = []
    for k in range(20, nz - 19, 40):
        a2 = a[k - 2:k + 3, cy - h:cy + h, cx - h:cx + h].mean(0); b2 = b[k - 2:k + 3, cy - h:cy + h, cx - h:cx + h].mean(0)
        X2 = np.fft.ifft2(np.fft.fft2(a2 - a2.mean()) * np.conj(np.fft.fft2(b2 - b2.mean()))).real
        pd.append({"z": k, "dyx_vox": subpix_peak(X2)[0:2]})
    out[v] = {"single_run": srun, "shape_single": list(s.shape), "shape_joint": list(j.shape),
              "fibre_corr_single_vs_joint": float(np.corrcoef(A.ravel(), B.ravel())[0, 1]),
              "fibre_std_ratio_joint_over_single": float(B.std() / A.std()),
              "shift_zyx_vox_single_rel_joint": subpix_peak(X),
              "peak_norm": float(X.max() / np.sqrt((Ab ** 2).sum() * (Bb ** 2).sum())),
              "by_depth": pd,
              "mask_centroid_yx_vox_single": [round(q, 2) for q in ndi.center_of_mass(ms)],
              "mask_centroid_yx_vox_joint": [round(q, 2) for q in ndi.center_of_mass(mj)],
              "mask_area_vox": [int(ms.sum()), int(mj.sum())]}
print(json.dumps(out, indent=1))
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
