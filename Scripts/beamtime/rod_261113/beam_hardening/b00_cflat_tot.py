"""Centre-flat ToT/hit and counts over time (fixed grid position, 58 h)."""
import json
import os

import numpy as np

ROOT = os.environ.get("ROD261113_ROOT", os.getcwd())
cf = np.load(os.path.join(ROOT, "npy", "cflats.npy")).astype(float)
cft = np.load(os.path.join(ROOT, "beam_hardening", "npy_tmp", "cflats_itot.npy")).astype(float)
names = json.load(open(os.path.join(ROOT, "npy", "cflat_names.json"), encoding="utf-8"))
F = np.load(os.path.join(ROOT, "npy", "flats.npy"))[10, 10].astype(float)
FT = np.load(os.path.join(ROOT, "beam_hardening", "npy_tmp", "flats_itot.npy"))[10, 10].astype(float)
g = ~np.load(os.path.join(ROOT, "npy", "badpix.npy"))
for i, nm in enumerate(names):
    print(f"{nm:18s} counts {cf[i][g].mean():8.1f}  ToT/hit {cft[i][g].sum() / cf[i][g].sum():.4f}")
print(f"{'grid (10,10)':18s} counts {F[g].mean():8.1f}  ToT/hit {FT[g].sum() / F[g].sum():.4f}")
