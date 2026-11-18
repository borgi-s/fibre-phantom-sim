"""Reduce run-3 projections to T(L) statistics per (volume, view, L bin, exit class, wall-sensitivity class),
plus geometric derivatives of L per bin and per-pixel residual maps.

For every volume V0..V3, view (iz, iy) and detector pixel: a = -ln(P / (F exp/60 gfac)), path length L through
the prism (bh_geom), wall sensitivity sens = (L(+20 um) - L(-20 um)) / 2, exit class (0 side wall, 1 downstream
end face, whose position depends on the unmeasured 30 mm length).
Ray selection: good pixel, 3 px detector border dropped, L(-20 um) > 0, sens <= 0.25 mm, X at Z=0 > -0.55 mm
(clear of the unknown object at lab z -0.74..-0.64 mm). Sens class 0: sens <= 0.05 mm, 1: 0.05 < sens <= 0.25.
Air rays: L(+60 um) == 0, |X(Z=0)| < 0.9 mm and outside the object band.
Geometric derivatives (sum over rays in the bin of dL/dp): tilt of the bar axis about lab y / x (tz, ty, per
rad), lateral shift (oz, oy, per mm), uniform dilation of the outline (dil, per mm), shift of the whole bar along
the beam (dz, per mm), bar length (len, per mm).

Outputs (OUT/red/): bins.npz arrays (4, 21, 21, NB, 2, 2), air.npz, pixmaps.npz.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bh_geom as G  # noqa: E402

ROOT = os.environ.get("ROD261113_ROOT", os.getcwd())
NPY = os.path.join(ROOT, "npy")
OUT = os.path.join(ROOT, "beam_hardening")
ITOT = os.path.join(OUT, "npy_tmp")
RED = os.path.join(OUT, "red")
os.makedirs(RED, exist_ok=True)
LEN = 30.0
SENS_MAX = 0.25
SENS_LO = 0.05
DW = 0.02
EDGES = np.arange(0.0, 36.01, 0.25)
NB = len(EDGES) - 1
LCLS = [(0.2, 3.0), (3.0, 10.0), (10.0, 20.0), (20.0, 36.0)]
DT, DO, DZ = 1e-3, 0.01, 0.1  # finite-difference steps: tilt rad, lateral mm, depth mm

mask = np.load(os.path.join(ROOT, "recon", "V0_r8_wall", "mask_pass2.npy"))
nrm, h, verts = G.polygon_from_mask(mask)
bad = np.load(os.path.join(NPY, "badpix.npy"))
good = ~bad
good[:3] = good[-3:] = False
good[:, :3] = good[:, -3:] = False
F_all = np.load(os.path.join(NPY, "flats.npy"))
FT_all = np.load(os.path.join(ITOT, "flats_itot.npy"))

ALLV = ["V0", "V1", "V2", "V3"]
vols = sys.argv[1:] or ALLV  # run volumes in parallel processes; b03b_merge.py sums the partial files
TAG = "" if vols == ALLV else "_" + "_".join(vols)
keys = ["n", "sumP", "sumF", "suma", "suma2", "sumL", "sumPT", "sumFT", "sumPraw_F",
        "d_tz", "d_ty", "d_oz", "d_oy", "d_dil", "d_dz", "d_len"]
acc = {k: np.zeros((4, 21, 21, NB, 2, 2)) for k in keys}
air = {k: np.zeros((4, 21, 21)) for k in ("n", "sumP", "sumF", "sumPT", "sumFT")}
pix_r = np.zeros((4, len(LCLS), 256, 256))
pix_n = np.zeros((4, len(LCLS), 256, 256))
t0 = time.time()
for v in vols:
    vi = ALLV.index(v)
    P_all = np.load(os.path.join(NPY, v + ".npy"))
    PT_all = np.load(os.path.join(ITOT, v + "_itot.npy"))
    s = G.EXP[v] / 60.0 * G.GFAC[v]
    du = G.D_UP[v]
    for iz in range(21):
        for iy in range(21):
            S, P = G.view_geom(iz, iy)
            pl = lambda **kw: G.path_lengths(S, P, nrm, h, kw.pop("d_up", du), kw.pop("length", LEN), **kw)[0]  # noqa: E731
            L, zlo, zhi, ein, eout = G.path_lengths(S, P, nrm, h, du, LEN)
            Lm = pl(offset=-DW)
            Lp = pl(offset=+DW)
            Lpp = pl(offset=+0.06)
            der = {"d_tz": (pl(tilt=(DT, 0.0)) - pl(tilt=(-DT, 0.0))) / (2 * DT),
                   "d_ty": (pl(tilt=(0.0, DT)) - pl(tilt=(0.0, -DT))) / (2 * DT),
                   "d_oz": (pl(shift=(DO, 0.0)) - pl(shift=(-DO, 0.0))) / (2 * DO),
                   "d_oy": (pl(shift=(0.0, DO)) - pl(shift=(0.0, -DO))) / (2 * DO),
                   "d_dil": (Lp - Lm) / (2 * DW),
                   "d_dz": (pl(d_up=du + DZ) - pl(d_up=du - DZ)) / (2 * DZ),
                   "d_len": (pl(length=LEN + DZ) - pl(length=LEN - DZ)) / (2 * DZ)}
            sens = (Lp - Lm) / 2.0
            x0, _ = G.x_at(S, P, 0.0)
            objok = x0 > -0.55
            Pk = P_all[iz, iy].astype(np.float64)
            Fk = F_all[iz, iy].astype(np.float64) * s
            with np.errstate(divide="ignore"):
                a = -np.log(np.clip(Pk, 0.5, None) / Fk)
            sel = good & objok & (Lm > 0) & (sens <= SENS_MAX)
            cls = eout.astype(int)
            scl = (sens > SENS_LO).astype(int)
            b = np.clip(np.digitize(L, EDGES) - 1, 0, NB - 1)
            PT = PT_all[iz, iy].astype(float)
            FT = FT_all[iz, iy].astype(float)
            for c in (0, 1):
                for sc in (0, 1):
                    m = sel & (cls == c) & (scl == sc)
                    bb = b[m]
                    ix = (vi, iz, iy, slice(None), c, sc)
                    acc["n"][ix] += np.bincount(bb, minlength=NB)
                    acc["sumP"][ix] += np.bincount(bb, Pk[m], NB)
                    acc["sumF"][ix] += np.bincount(bb, Fk[m], NB)
                    acc["sumPraw_F"][ix] += np.bincount(bb, Fk[m] / s, NB)
                    acc["suma"][ix] += np.bincount(bb, a[m], NB)
                    acc["suma2"][ix] += np.bincount(bb, a[m] ** 2, NB)
                    acc["sumL"][ix] += np.bincount(bb, L[m], NB)
                    acc["sumPT"][ix] += np.bincount(bb, PT[m], NB)
                    acc["sumFT"][ix] += np.bincount(bb, FT[m], NB)
                    for k, d in der.items():
                        acc[k][ix] += np.bincount(bb, d[m], NB)
            ma = good & objok & (Lpp == 0) & (np.abs(x0) < 0.9)
            air["n"][vi, iz, iy] = ma.sum()
            air["sumP"][vi, iz, iy] = Pk[ma].sum()
            air["sumF"][vi, iz, iy] = Fk[ma].sum()
            air["sumPT"][vi, iz, iy] = PT[ma].sum()
            air["sumFT"][vi, iz, iy] = FT[ma].sum()
            nb_ = np.bincount(b[sel], minlength=NB)
            mb_ = np.bincount(b[sel], a[sel], NB) / np.maximum(nb_, 1)
            r = a - mb_[b]
            for li, (lo, hi) in enumerate(LCLS):
                m = sel & (L >= lo) & (L < hi)
                pix_r[vi, li][m] += r[m]
                pix_n[vi, li][m] += 1
        print(v, "iz", iz, f"{time.time() - t0:.0f} s", flush=True)
    del P_all, PT_all
np.savez(os.path.join(RED, f"bins{TAG}.npz"), edges=EDGES, **acc)
np.savez(os.path.join(RED, f"air{TAG}.npz"), **air)
np.savez(os.path.join(RED, f"pixmaps{TAG}.npz"), r=pix_r, n=pix_n, lcls=np.array(LCLS))
np.save(os.path.join(RED, "polygon_verts.npy"), verts)
print("done", f"{time.time() - t0:.0f} s")
