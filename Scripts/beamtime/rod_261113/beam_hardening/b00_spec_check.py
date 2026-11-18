"""Quick check of the spectral model: reproduces the group-meeting numbers (no threshold change) and shows
the threshold / sharing effect."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bh_spec as M  # noqa: E402

t0 = time.time()
for kind in ("Si", "CdTe"):
    for sig in (0.0, 8.0):
        det = M.sensor(kind, sigma_um=sig)
        for tAl in (0.0, 0.5, 1.0):
            w = M.source(0.0, 0.0) * M.filters(tAl) * det
            T = M.T_of_L(w, np.array([4.0, 30.0]))
            print(f"{kind} sigma {sig} Al {tAl}: T4 {T[0]:.3f} T30 {T[1]:.4f} meanE {M.mean_edep(w):.1f}")
print("eff Si/CdTe at 20,40,60,80,100 keV:")
dS, dC = M.sensor("Si", sigma_um=0.0), M.sensor("CdTe", sigma_um=0.0)
for e in (15, 20, 40, 60, 80, 100):
    i = np.argmin(abs(M.E - e))
    print(e, round(dS[i], 4), round(dC[i], 4), "mu_c", round(M.MU_C[i], 4))
print(f"{time.time() - t0:.1f} s")
