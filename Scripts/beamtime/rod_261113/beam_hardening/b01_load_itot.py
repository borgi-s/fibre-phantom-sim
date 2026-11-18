"""Load the run-3 iToT frames (integrated time over threshold per pixel) into indexed stacks.

Same indexing as s02_load_raw.py (acquisition order, k = iz*21 + iy, zd outer, yd inner).
iToT / Event per pixel = mean ToT per hit (uncalibrated deposited-energy proxy).

Usage: python -I b01_load_itot.py RAWDIR OUTDIR
Writes OUTDIR/{flats,V0,V1,V2,V3}_itot.npy (21,21,256,256) uint32 and cflats_itot.npy, itot_meta.json.
"""
import glob
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
pat = re.compile(r"^(.+?)_e(\d+)s_(\d\d_\d\d_\d\d_\d\d_\d\d_\d\d)_iToT\.txt$")


def read_img(p):
    with open(p, "r", encoding="utf-8") as f:
        a = np.array(f.read().split(), dtype=np.int64)
    assert a.size == 65536, (p, a.size)
    return a.reshape(256, 256)


recs = []
for fp in sorted(glob.glob(os.path.join(RAW, "*_iToT.txt"))):
    b = os.path.basename(fp)
    m = pat.match(b)
    if not m:
        print("skip", b)
        continue
    t = datetime.strptime(m.group(3), "%y_%m_%d_%H_%M_%S").timestamp()
    recs.append(dict(file=b, tag=m.group(1), exp=int(m.group(2)), t=t))
recs.sort(key=lambda r: r["t"])
groups = {"Flat": "flats", "Proj_V0": "V0", "Proj_V1": "V1", "Proj_V2": "V2", "Proj_V3": "V3"}
stacks = {v: np.zeros((21, 21, 256, 256), np.uint32) for v in groups.values()}
cnt = {v: 0 for v in groups.values()}
cfl, names = [], []
gmax = 0
t0 = time.time()
for n, r in enumerate(recs):
    img = read_img(os.path.join(RAW, r["file"]))
    gmax = max(gmax, int(img.max()))
    if r["tag"].startswith("CFlat"):
        cfl.append(img)
        names.append(r["tag"])
    else:
        g = groups[r["tag"]]
        iz, iy = divmod(cnt[g], 21)
        stacks[g][iz, iy] = img
        cnt[g] += 1
    if n % 200 == 0:
        print(n, len(recs), f"{time.time() - t0:.0f} s", flush=True)
assert gmax < 2 ** 32
print("counts", cnt, "max iToT", gmax)
for g, s in stacks.items():
    np.save(os.path.join(OUT, g + "_itot.npy"), s)
np.save(os.path.join(OUT, "cflats_itot.npy"), np.array(cfl).astype(np.uint32))
json.dump({"cflat_names": names, "counts": cnt, "max": gmax}, open(os.path.join(OUT, "itot_meta.json"), "w",
                                                                     encoding="utf-8"))
print("done", f"{time.time() - t0:.0f} s")
