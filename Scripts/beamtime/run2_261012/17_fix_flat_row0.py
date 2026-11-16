"""Run 2: replace the first flat row (iz = 0), taken during a source transient in the first 15 min.

flat_2[0, iy] = flat_2[1, iy] x smooth(flat_1[0, iy] / flat_1[1, iy]), with run 1 (261008, same
grid and geometry, stable source) giving the illumination change from row 1 to row 0.
The ratio is smoothed (sigma 8 px) so run-1 photon noise does not enter. Keeps flats_orig.npy.
usage: 17_fix_flat_row0.py <run2 npy dir> <run1 npy dir>
"""
import os
import sys

import numpy as np
from scipy import ndimage as ndi

D2, D1 = sys.argv[1], sys.argv[2]
orig = f"{D2}/flats_orig.npy"
if not os.path.exists(orig):
    os.replace(f"{D2}/flats.npy", orig)
F2 = np.load(orig)
F1 = np.load(f"{D1}/flats.npy", mmap_mode="r")
c = slice(64, 192)
out = F2.copy()
for iy in range(21):
    r = ndi.gaussian_filter(F1[0, iy].astype(np.float64), 8) / ndi.gaussian_filter(F1[1, iy].astype(np.float64), 8)
    new = F2[1, iy] * r
    print(iy, "run1 ratio", round(float(np.median(r[c, c])), 4), "run2 measured ratio",
          round(float(np.median(F2[0, iy, c, c]) / np.median(F2[1, iy, c, c])), 4))
    out[0, iy] = np.clip(np.round(new), 0, 65535).astype(np.uint16)
np.save(f"{D2}/flats.npy", out)
print("flats.npy rewritten, row 0 rebuilt")
