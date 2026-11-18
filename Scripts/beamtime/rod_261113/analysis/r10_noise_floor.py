"""Photon-noise floor of the data term: var(-ln P/F) = 1/P + 1/F per ray (Poisson, projection and its own
grid-position flat), averaged over rays behind the bar (P/F < 0.6), in the solver's units (/dref^2).
Compare with the CG data loss mean((model - r)^2) (which averages over all rays, incl. zero-weight ones)."""
import os
import sys

import numpy as np

NPY, vol, dref = sys.argv[1], sys.argv[2], float(sys.argv[3])
F = np.load(os.path.join(NPY, "flats.npy")).astype(np.float64)
P = np.load(os.path.join(NPY, f"{vol}.npy")).astype(np.float64)
bad = np.load(os.path.join(NPY, "badpix.npy"))
exp = 120.0 if vol == "V0" else 90.0
T = P / np.maximum(F * exp / 60.0, 1)
var = 1.0 / np.maximum(P, 1) + 1.0 / np.maximum(F, 1)
good = (~bad)[None, None] & (T < 0.6) & (T > 0.01)
allr = (~bad)[None, None] & (T > 0.01)
v_bar = var[good].mean()
print(f"{vol}: rays behind bar {good.mean():.3f} of all; mean var(b) behind bar {v_bar:.5f} (sd {np.sqrt(v_bar):.4f}); "
      f"over all rays {var[allr].mean():.5f}")
print(f"noise floor in solver units (/dref^2, dref {dref}): behind-bar {v_bar / dref ** 2:.4f}, "
      f"all-ray mean {var[allr].mean() / dref ** 2:.4f}")
print(f"median counts behind bar: P {np.median(P[good]):.0f}, F {np.median(F[good]):.0f}")
