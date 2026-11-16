import glob, os, sys
import numpy as np
D = sys.argv[1]
fs = sorted(glob.glob(os.path.join(D, "ADVACAM_LOG", "*.poslog")))
rows = []
keys = ["xs", "ys", "zs", "yd", "zd", "xd", "zx"]
for f in fs:
    mot = {}
    with open(f, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.split()
            if len(p) == 3:
                try:
                    mot[p[0]] = float(p[1])
                except ValueError:
                    pass
            if "voltage" in line or "current" in line:
                kv = line.strip()
    rows.append([mot.get(k, np.nan) for k in keys])
a = np.array(rows)
print(len(fs), "files; last kv line:", kv)
for k, col in zip(keys, a.T):
    u = np.unique(np.round(col, 4))
    print(k, len(u), u[:8], "...", u[-4:])
# ratio yd/ys where both vary
m = (np.abs(a[:, 1] - np.median(a[:, 1])) > 1)
ys, yd, zs, zd = a[:, 1], a[:, 3], a[:, 2], a[:, 4]
A = np.c_[ys, np.ones_like(ys)]
print("fit yd vs ys slope:", np.linalg.lstsq(A, yd, rcond=None)[0])
A = np.c_[zs, np.ones_like(zs)]
print("fit zd vs zs slope:", np.linalg.lstsq(A, zd, rcond=None)[0])
