"""Tile-to-tile offsets at the same grid index (absorption images, 30 s)."""
import sys, os, numpy as np
from scipy import ndimage as ndi
D, F = sys.argv[1], sys.argv[2]
EXP = int(sys.argv[3]) if len(sys.argv) > 3 else 30  # projection exposure in s (carbon run: 120)
flat = np.load(os.path.join(D, "flats.npy"), mmap_mode="r")
bad = np.load(os.path.join(D, "badpix.npy"))
bp = lambda a: ndi.gaussian_filter(a, 1.5) - ndi.gaussian_filter(a, 10)


def ab(t, iz, iy):
    P = np.load(os.path.join(D, f"proj_Proj_T{t}_e{EXP:02d}.npy"), mmap_mode="r")[iz, iy].astype(float)
    f = flat[iz, iy].astype(float)
    a = -np.log((P / f.clip(1)).clip(1e-3))
    a[bad] = (ndi.gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(ndi.gaussian_filter((~bad).astype(np.float32), 1.5), 1e-6))[bad]  # fill from good neighbours (bad clusters up to 7 px)
    return a


def ncc_search(a, b, rng):
    """b shifted by (dr,dc) relative to a: maximise NCC over overlap (integer, then parabola)."""
    best = (-2, 0, 0)
    A, B = bp(a), bp(b)
    for dr in range(-rng, rng + 1, 2):
        for dc in range(-rng, rng + 1, 2):
            r0, r1 = max(0, dr), min(256, 256 + dr)
            c0, c1 = max(0, dc), min(256, 256 + dc)
            if (r1 - r0) * (c1 - c0) < 40 * 200:
                continue
            x = A[r0:r1, c0:c1]; y = B[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
            v = np.corrcoef(x.ravel(), y.ravel())[0, 1]
            if v > best[0]:
                best = (v, dr, dc)
    v, br, bc = best
    for dr in range(br - 2, br + 3):
        for dc in range(bc - 2, bc + 3):
            r0, r1 = max(0, dr), min(256, 256 + dr)
            c0, c1 = max(0, dc), min(256, 256 + dc)
            x = A[r0:r1, c0:c1]; y = B[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
            vv = np.corrcoef(x.ravel(), y.ravel())[0, 1]
            if vv > best[0]:
                best = (vv, dr, dc)
    return best


for iz, iy in [(10, 10), (5, 5), (15, 15)]:
    a1 = ab(1, iz, iy)
    for t in (2, 3, 4):
        print(iz, iy, "T1 -> T%d" % t, ncc_search(a1, ab(t, iz, iy), 220), flush=True)
