"""Run 2: are the first flats (grid row iz = 0) off? Flat median vs acquisition order and time.

Also compares the projections of the same row against the next row, to tell a source
change during the flats (flat off, projections fine) from a real illumination edge.
usage: 16_flat_row0_check.py <npy dir>
"""
import json
import sys

import numpy as np

D = sys.argv[1]
meta = json.load(open(f"{D}/meta.json", encoding="utf-8"))
F = np.load(f"{D}/flats.npy", mmap_mode="r")
c = slice(64, 192)
fl = sorted([m for m in meta if m["tag"] == "Flat"], key=lambda m: m["start_time"])
t0 = fl[0]["start_time"]
print("first 45 flats in acquisition order: (iz, iy), minutes, median counts")
for m in fl[:45]:
    print(m["iz"], m["iy"], round((m["start_time"] - t0) / 60, 1), float(np.median(F[m["iz"], m["iy"], c, c])))
fmed = np.median(F[:, :, c, c], axis=(2, 3))
print("row means iz 0..3:", [round(float(fmed[i, 1:].mean()), 1) for i in range(4)], " iy=0 column iz 0..3:", fmed[:4, 0])
for t in (1, 3):
    P = np.load(f"{D}/proj_Proj_T{t}_e30.npy", mmap_mode="r")
    pm = np.median(P[:, :, c, c], axis=(2, 3))
    print(f"T{t} proj row means iz 0..3:", [round(float(pm[i, 1:].mean()), 1) for i in range(4)])
