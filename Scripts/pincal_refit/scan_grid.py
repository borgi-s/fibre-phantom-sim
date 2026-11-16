import glob, os, sys
import numpy as np
D = os.path.join(os.environ.get("PLENO_DATA_DIR", "data"), "Data", "250905_Plenoptic_Scan_Glassfiber_Cube_Al0p5mm")
fs = sorted(glob.glob(os.path.join(D, "ADVACAM_LOG", "*.poslog")))
keys = ["xs", "ys", "zs", "yd", "zd"]
rows = []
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
            if line.startswith("Source setpoint voltage"):
                kv = line.strip()
    rows.append([mot[k] for k in keys])
a = np.array(rows)
print(kv)
np.save(os.path.join(os.path.dirname(__file__), "scan250905_motors.npy"), a)
for x in np.unique(a[:, 0]):
    s = a[a[:, 0] == x]
    print("xs", x, "n", len(s))
    from collections import Counter
    c = Counter((round(r[1], 4), round(r[3], 4)) for r in s)
    print("  (ys,yd) combos:", len(c), sorted(c.items())[:30])
    c = Counter((round(r[2], 4), round(r[4], 4)) for r in s)
    print("  (zs,zd) combos:", len(c), sorted(c.items())[:30])
print("first 30 rows")
print(a[:30])
