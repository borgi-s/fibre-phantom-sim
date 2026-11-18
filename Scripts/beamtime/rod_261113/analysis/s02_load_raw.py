"""Load run-3 (261113 glass rod) raw Timepix3 Event frames into indexed stacks.

No poslogs in the archive, so the grid index comes from acquisition order:
plen_grid loops zd (outer, iz) then yd (inner, iy), not serpentine, so k = iz*21 + iy
in timestamp order. Verified afterwards from the row-change time gaps.

Usage: python -I s02_load_raw.py RAWDIR OUTDIR
Writes OUTDIR/npy/{flats,V0,V1,V2,V3}.npy (21,21,256,256) uint16 (after a max check),
cflats.npy (6,256,256), meta.json.
"""
import glob
import json
import os
import re
import sys
from datetime import datetime

import numpy as np

RAW, OUT = sys.argv[1], sys.argv[2]
NPY = os.path.join(OUT, "npy")
os.makedirs(NPY, exist_ok=True)
pat = re.compile(r"^(.+?)_e(\d+)s_(\d\d_\d\d_\d\d_\d\d_\d\d_\d\d)_Event\.txt$")


def read_img(p):
    with open(p, "r", encoding="utf-8") as f:
        a = np.array(f.read().split(), dtype=np.int64)
    assert a.size == 65536, (p, a.size)
    return a.reshape(256, 256)


def read_dsc(p):
    txt = open(p, "r", encoding="utf-8", errors="replace").read()
    out = {}
    for key, name in (("acq_time", "Acq time"), ("start_time", "Start time"), ("thr", "Threshold"), ("hv", "HV")):
        m = re.search(r'"' + re.escape(name) + r'" \(.*?\n.*?\n([0-9.eE+-]+)', txt)
        out[key] = float(m.group(1)) if m else None
    m = re.search(r'"ChipboardID".*?\n.*?\n(\S+)', txt)
    out["chip"] = m.group(1) if m else None
    m = re.search(r"Type=(\S+) matrix width=(\d+) height=(\d+)", txt)
    out["type"] = m.group(1) if m else None
    return out


files = sorted(glob.glob(os.path.join(RAW, "*_Event.txt")))
recs = []
for ev in files:
    b = os.path.basename(ev)
    m = pat.match(b)
    if not m:
        print("skip", b)
        continue
    tag, ee, ts = m.group(1), int(m.group(2)), m.group(3)
    t = datetime.strptime(ts, "%y_%m_%d_%H_%M_%S")
    recs.append(dict(file=b, tag=tag, exp=ee, ts=ts, t=t.timestamp()))
recs.sort(key=lambda r: r["t"])

groups = {"Flat": "flats", "Proj_V0": "V0", "Proj_V1": "V1", "Proj_V2": "V2", "Proj_V3": "V3"}
stacks = {v: np.zeros((21, 21, 256, 256), np.int64) for v in groups.values()}
counters = {v: 0 for v in groups.values()}
cfl, cfl_names = [], []
gmax = 0
for r in recs:
    ev = os.path.join(RAW, r["file"])
    img = read_img(ev)
    r.update(read_dsc(ev + ".dsc"))
    r["sum"] = int(img.sum())
    r["max"] = int(img.max())
    r["n_zero"] = int((img == 0).sum())
    gmax = max(gmax, r["max"])
    if r["tag"].startswith("CFlat"):
        cfl.append(img)
        cfl_names.append(r["tag"])
        r["kind"] = "cflat"
    else:
        g = groups[r["tag"]]
        k = counters[g]
        iz, iy = divmod(k, 21)
        stacks[g][iz, iy] = img
        counters[g] += 1
        r.update(kind=g, k=k, iz=iz, iy=iy)
    del r["t"]
print("counters", counters, "global max count", gmax)
dt = np.uint16 if gmax < 65535 else np.uint32
for g, s in stacks.items():
    np.save(os.path.join(NPY, g + ".npy"), s.astype(dt))
np.save(os.path.join(NPY, "cflats.npy"), np.array(cfl).astype(dt))
json.dump(cfl_names, open(os.path.join(NPY, "cflat_names.json"), "w", encoding="utf-8"))
json.dump(recs, open(os.path.join(NPY, "meta.json"), "w", encoding="utf-8"), indent=0)
print("saved dtype", dt, "n records", len(recs))
