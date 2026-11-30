"""Shift-and-add refocus stacks for all 4 tiles, stitched into one mosaic volume.

Image axes (from tile-to-tile registration): +sample y -> +row, +sample z -> +col, so the
per-step image shift of a plane with magnification M' is c * (ky, kz) px,
c = (M'/M - 1) * 19 / 0.055.
Depth (mm, + = towards detector) = SDD * (1/M' - 1/M).
"""
import sys, os, json, numpy as np
from scipy import ndimage as ndi
D, OUT, EXP = sys.argv[1], sys.argv[2], int(sys.argv[3])
# optional (carbon run): argv[4] M (default 22.8), argv[5] flat exposure s (default 30),
# argv[6] json {"1": [row, col], ...} tile origins in the mosaic (default: run 2 registration below)
SDD, M, STEP, PX = 1124.46, 22.8, 19.0, 0.055
if len(sys.argv) > 4:
    M = float(sys.argv[4])
FLAT_EXP = float(sys.argv[5]) if len(sys.argv) > 5 else 30.0
cs = np.arange(-6.0, 6.01, 0.25)
Mp = M + cs * PX * M / STEP
depth_um = 1000 * SDD * (1 / Mp - 1 / M)
flat = np.load(os.path.join(D, "flats.npy"), mmap_mode="r")
bad = np.load(os.path.join(D, "badpix.npy"))
OFF = {1: (0, 0), 2: (-187, 3), 3: (-3, -187), 4: (-190, -184)}  # tile origin in mosaic (row, col); run 2 registration 2026-10-19
if len(sys.argv) > 6:
    OFF = {int(k): tuple(int(round(x)) for x in v) for k, v in json.load(open(sys.argv[6], encoding="utf-8")).items()}
r0 = min(o[0] for o in OFF.values()); c0 = min(o[1] for o in OFF.values())
H = 256 + max(o[0] for o in OFF.values()) - r0; W = 256 + max(o[1] for o in OFF.values()) - c0
acc = np.zeros((len(cs), H, W), np.float32); wsum = np.zeros((H, W), np.float32)
ones = np.ones((256, 256), np.float32)
taper = np.outer(np.hanning(256) + 0.05, np.hanning(256) + 0.05).astype(np.float32)
for t in (1, 2, 3, 4):
    P = np.load(os.path.join(D, f"proj_Proj_T{t}_e{EXP:02d}.npy"), mmap_mode="r")
    A = np.empty((21, 21, 256, 256), np.float32)
    for iz in range(21):
        for iy in range(21):
            I0 = flat[iz, iy].astype(np.float32) * EXP / FLAT_EXP
            a = -np.log((P[iz, iy].astype(np.float32) / I0.clip(0.1)).clip(1e-3))
            a[bad] = (ndi.gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(ndi.gaussian_filter((~bad).astype(np.float32), 1.5), 1e-6))[bad]  # fill from good neighbours (bad clusters up to 7 px)
            A[iz, iy] = a
    stack = np.zeros((len(cs), 256, 256), np.float32)
    for j, c in enumerate(cs):
        s = np.zeros((256, 256)); n = np.zeros((256, 256))
        for iz in range(21):
            for iy in range(21):
                sh = (-c * (iy - 10), -c * (iz - 10))  # undo shift c*(ky,kz)
                s += ndi.shift(A[iz, iy], sh, order=1, cval=0.0)
                n += ndi.shift(ones, sh, order=1, cval=0.0)
        stack[j] = s / np.maximum(n, 1)
    np.save(os.path.join(OUT, f"stack_T{t}_e{EXP:02d}.npy"), stack)
    ro, co = OFF[t][0] - r0, OFF[t][1] - c0
    acc[:, ro:ro + 256, co:co + 256] += stack * taper
    wsum[ro:ro + 256, co:co + 256] += taper
    print("tile", t, "done", flush=True)
mos = acc / np.maximum(wsum, 1e-6)
np.save(os.path.join(OUT, f"mosaic_e{EXP:02d}.npy"), mos)
json.dump(dict(cs=cs.tolist(), Mp=Mp.tolist(), depth_um=depth_um.tolist(), px_um=1000 * PX / M,
               offsets=OFF), open(os.path.join(OUT, "stack_meta.json"), "w", encoding="utf-8"), indent=1)
print("mosaic", mos.shape)
