"""Shift-and-add refocus stacks (unfiltered tomosynthesis) for run 3, one per volume.

Geometry (single tile, M_arg 9.5 for every volume, SDD 1124.46 mm):
  plane at depth d (mm, + = towards detector) has magnification M' = 1 / (1/M + d/SDD);
  its image moves by c*(ky, kz) px per grid step, c = (M'/M - 1) * 19 / 0.055,
  with ky (yd index) -> image rows and kz (zd index) -> image columns (run 1/2 convention);
  the pairing is re-checked here (mode 'swap' uses ky -> cols).
Line integrals: a = -log(P / (F * exp/60 * g_v)), g_v = per-volume source factor from the centre
flats (mean of the flats bracketing the volume / CFlat_flatsdone). Bad pixels filled from neighbours.
The stack is in central-view image coordinates (pixel 55 um / M' at depth d).

Usage: python -I s04_refocus.py OUTDIR [pairing-check]
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fn
from scipy import ndimage as ndi

OUT = sys.argv[1]
NPY = os.path.join(OUT, "npy")
SDD, M, STEP, PX = 1124.46, 9.5, 19.0, 0.055
EXP = {"V0": 120, "V1": 90, "V2": 90, "V3": 90}
torch.set_num_threads(max(1, os.cpu_count() - 1))

qc = json.load(open(os.path.join(OUT, "qc.json"), encoding="utf-8"))
cm = qc["cflat_mean"]
# order: pre, flatsdone, V0end, V1end, V2end, V3end
cf = {k.replace("CFlat_", ""): v for k, v in cm.items()}
br = {"V0": ("flatsdone", "V0end"), "V1": ("V0end", "V1end"), "V2": ("V1end", "V2end"), "V3": ("V2end", "V3end")}
gfac = {v: 0.5 * (cf[a] + cf[b]) / cf["flatsdone"] for v, (a, b) in br.items()}

F = np.load(os.path.join(NPY, "flats.npy")).astype(np.float32)
bad = np.load(os.path.join(NPY, "badpix.npy"))
wgood = ndi.gaussian_filter((~bad).astype(np.float32), 1.5)


def line_integrals(v):
    P = np.load(os.path.join(NPY, v + ".npy")).astype(np.float32)
    A = np.empty((441, 256, 256), np.float32)
    s = EXP[v] / 60.0 * gfac[v]
    for iz in range(21):
        for iy in range(21):
            a = -np.log(np.clip(P[iz, iy] / np.maximum(F[iz, iy] * s, 0.1), 1e-3, None))
            fill = ndi.gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(wgood, 1e-6)
            a[bad] = fill[bad]
            A[iz * 21 + iy] = a
    return A


def c_of_depth(d):
    Mp = 1.0 / (1.0 / M + d / SDD)
    return (Mp / M - 1.0) * STEP / PX, Mp


ky = torch.tensor([iy - 10 for iz in range(21) for iy in range(21)], dtype=torch.float32)
kz = torch.tensor([iz - 10 for iz in range(21) for iy in range(21)], dtype=torch.float32)
rr, cc = torch.meshgrid(torch.arange(256, dtype=torch.float32), torch.arange(256, dtype=torch.float32), indexing="ij")


def refocus(A, depths, swap=False):
    X = torch.from_numpy(A)[:, None]
    X = torch.cat([X, torch.ones_like(X)], 1)  # data + weight channel
    out = np.zeros((len(depths), 256, 256), np.float32)
    for j, d in enumerate(depths):
        c, _ = c_of_depth(d)
        sr, sc = (-c * kz, -c * ky) if swap else (-c * ky, -c * kz)  # shift that undoes the plane's motion
        # ndi.shift semantics: out[i] = in[i - sh]  -> sample at (r - sr, c - sc)
        gr = rr[None] - sr[:, None, None]
        gc = cc[None] - sc[:, None, None]
        grid = torch.stack([2 * gc / 255 - 1, 2 * gr / 255 - 1], -1)
        Y = Fn.grid_sample(X, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        s = Y[:, 0].sum(0)
        n = Y[:, 1].sum(0)
        out[j] = (s / n.clamp(min=1.0)).numpy()
    return out


def hp_energy(img, sig=4):
    h = img - ndi.gaussian_filter(img, sig)
    return float(np.std(h[64:192, 64:192]))


if len(sys.argv) > 2 and sys.argv[2] == "pairing-check":
    A = line_integrals("V0")
    ds = np.array([-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0])
    for sw in (False, True):
        st = refocus(A, ds, swap=sw)
        print("swap" if sw else "normal", [round(hp_energy(s), 5) for s in st])
    sys.exit(0)

depths = np.round(np.arange(-6.0, 6.0001, 0.05), 4)
meta = dict(depths_mm=depths.tolist(), c_px=[c_of_depth(d)[0] for d in depths], Mp=[c_of_depth(d)[1] for d in depths],
            px_um_at_focus=1000 * PX / M, gfac=gfac, SDD=SDD, M=M)
json.dump(meta, open(os.path.join(NPY, "refocus_meta.json"), "w", encoding="utf-8"), indent=0)
VOLS = ["V0", "V1", "V2", "V3"]
chans = []
for v in VOLS:
    A = line_integrals(v)
    np.save(os.path.join(NPY, f"lineint_centre_{v}.npy"), A[220])
    np.save(os.path.join(NPY, f"lineint_mean_{v}.npy"), A.mean(0))
    # split-half (checkerboard of view parity) for the noise estimate
    par = np.array([(iz + iy) % 2 for iz in range(21) for iy in range(21)])
    chans += [np.where(par[:, None, None] == 0, A, 0), np.where(par[:, None, None] == 1, A, 0)]
    print(v, "gfac", round(gfac[v], 4), flush=True)
par = np.array([(iz + iy) % 2 for iz in range(21) for iy in range(21)]).astype(np.float32)
w0 = np.broadcast_to((1 - par)[:, None, None], (441, 256, 256))
w1 = np.broadcast_to(par[:, None, None], (441, 256, 256))
X = torch.from_numpy(np.stack(chans + [w0, w1], 1).astype(np.float32))  # (441, 2*4+2, 256, 256)
del chans
nd = len(depths)
stacks = {v: np.zeros((2, nd, 256, 256), np.float32) for v in VOLS}
for j, d in enumerate(depths):
    c, _ = c_of_depth(d)
    sr, sc = -c * ky, -c * kz
    gr = rr[None] - sr[:, None, None]
    gc = cc[None] - sc[:, None, None]
    grid = torch.stack([2 * gc / 255 - 1, 2 * gr / 255 - 1], -1)
    Y = Fn.grid_sample(X, grid, mode="bilinear", padding_mode="zeros", align_corners=True).sum(0).numpy()
    n0, n1 = Y[-2], Y[-1]
    for i, v in enumerate(VOLS):
        stacks[v][0, j] = Y[2 * i] / np.maximum(n0, 0.5)
        stacks[v][1, j] = Y[2 * i + 1] / np.maximum(n1, 0.5)
    if j == nd // 2:
        np.save(os.path.join(NPY, "nviews_focus.npy"), n0 + n1)
    if j % 20 == 0:
        print("depth", d, flush=True)
for v in VOLS:
    np.save(os.path.join(NPY, f"stackhalves_{v}.npy"), stacks[v].astype(np.float16))  # (2, nd, 256, 256): even/odd views
    st = stacks[v].mean(0)
    print(v, "stack", st.shape, "range", float(st.min()), float(st.max()), flush=True)
