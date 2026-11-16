"""Find detector pixels that are fine in the flats but wrong in the projections.

A pixel that is always too bright or too dark shows up in the average of the 441 absorption
images of a tile as an outlier against its 5x5 neighbourhood, because the sample structure
averages out over the grid (the image moves by up to ~70 px between views) while a pixel
defect stays at the same place. Writes badpix_proj.npy (union with the flat-based list).
"""
import sys

import numpy as np
from scipy import ndimage as ndi

D = sys.argv[1]
F = np.load(f"{D}/flats.npy").astype(np.float32)
bad0 = np.load(f"{D}/badpix.npy")
means = []
for t in (1, 2, 3, 4):
    P = np.load(f"{D}/proj_Proj_T{t}_e30.npy").astype(np.float32)
    A = -np.log(np.clip(P / np.clip(F, 1, None), 1e-3, None))
    means.append(A.mean(axis=(0, 1)))
m = np.mean(means, axis=0)
dev = m - ndi.median_filter(m, 5)
s = 1.4826 * np.median(np.abs(dev[~bad0]))
new = (np.abs(dev) > 8 * s) & ~bad0
print(f"flat-based bad pixels {bad0.sum()}, extra from projections {new.sum()} (threshold 8 x {s:.4f})")
for r, c in np.argwhere(new)[:30]:
    print(f"  row {r} col {c}: offset {dev[r, c]:+.3f} (robust sigma {s:.4f})")
np.save(f"{D}/badpix_proj.npy", bad0 | new)
