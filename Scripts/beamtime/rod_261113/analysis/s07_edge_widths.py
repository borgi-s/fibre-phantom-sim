"""Bar width from the in-focus wall edges of the high-pass refocus slices (run 3).

Profile of the high-pass slice averaged over a 60 px band through the centre; on each side the wall
is the zero crossing between the dark outer undershoot and the bright inner rim (steepest rise).
Widths are converted to mm at the slice's own magnification M'(d) (px_sample = 55 um / M').

Usage: python -I s07_edge_widths.py OUTDIR
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

OUT = sys.argv[1]
NPY = os.path.join(OUT, "npy")
rm = json.load(open(os.path.join(NPY, "refocus_meta.json"), encoding="utf-8"))
depths = np.array(rm["depths_mm"])
Mp = np.array(rm["Mp"])
VOLS = ["V0", "V1", "V2", "V3"]


def edges(p):
    """Steepest rise on the left half and steepest fall on the right half (sub-px)."""
    g = np.gradient(ndi.gaussian_filter1d(p, 1.0))
    out = []
    for sl, sgn in ((slice(14, 110), 1), (slice(146, 243), -1)):  # excludes the view-boundary frame at <10 / >246 px
        gg = sgn * g[sl]
        i = int(np.argmax(gg))
        if 0 < i < len(gg) - 1:
            den = gg[i - 1] - 2 * gg[i] + gg[i + 1]
            i = i + (0.5 * (gg[i - 1] - gg[i + 1]) / den if den != 0 else 0)
        out.append(sl.start + i)
    return out


res = {}
for v in VOLS:
    st = np.load(os.path.join(NPY, f"stackhalves_{v}.npy")).astype(np.float32).mean(0)
    r = {}
    for d in (-2.0, -1.0, 0.5, 1.0, 2.0):
        j = int(np.argmin(np.abs(depths - d)))
        im = st[j] - ndi.gaussian_filter(st[j], 8)
        pz = im[100:160].mean(0)  # along cols (z)
        py = im[:, 100:160].mean(1)  # along rows (y)
        ez, ey = edges(pz), edges(py)
        px_mm = 0.055 / Mp[j]
        r[str(d)] = dict(edges_cols=[round(x, 2) for x in ez], edges_rows=[round(x, 2) for x in ey],
                         width_z_mm=round((ez[1] - ez[0]) * px_mm, 4), width_y_mm=round((ey[1] - ey[0]) * px_mm, 4),
                         centre_cols=round(0.5 * (ez[0] + ez[1]), 2), centre_rows=round(0.5 * (ey[0] + ey[1]), 2),
                         centre_mm_from_axis_z=round((0.5 * (ez[0] + ez[1]) - 127.5) * px_mm, 4),
                         centre_mm_from_axis_y=round((0.5 * (ey[0] + ey[1]) - 127.5) * px_mm, 4))
    res[v] = r
    print(v, json.dumps(r))
json.dump(res, open(os.path.join(OUT, "edge_widths.json"), "w", encoding="utf-8"), indent=1)
