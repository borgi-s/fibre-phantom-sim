"""How far each exposure's reconstruction is from the 30 s one (same settings).

For every saved cross-section and both side cuts, inside the cube: RMS difference to the 30 s
recon divided by the fibre-resin contrast of the 30 s recon (lower is better; this is the
grain added by fewer photons), and the correlation with the 30 s recon.
"""
import json
import sys

import numpy as np

rd = sys.argv[1]
suffix = sys.argv[2] if len(sys.argv) > 2 else "wz5e6"  # "k" = smoothing scaled to each exposure's noise
runs = {1: f"e01_raw_{suffix}", 5: f"e05_raw_{suffix}", 10: f"e10_raw_{suffix}", 30: "e30_raw_wz5e6"}
ref = np.load(f"{rd}/{runs[30]}/slices.npz")
st = json.load(open(f"{rd}/{runs[30]}/summary.json", encoding="utf-8"))["stats"]
contrast = st["fibre_mean"] - st["resin_mean"]
keys = [k for k in ref.files if k != "zs"]
out = {}
for e, r in runs.items():
    s = np.load(f"{rd}/{r}/slices.npz")
    a = np.concatenate([s[k][ref[k] != 0].ravel() for k in keys])
    b = np.concatenate([ref[k][ref[k] != 0].ravel() for k in keys])
    out[e] = {"rms_diff_over_contrast": float(np.sqrt(np.mean((a - b) ** 2)) / contrast),
              "corr_with_30s": float(np.corrcoef(a, b)[0, 1])}
    print(f"{e:2d} s: difference to 30 s = {out[e]['rms_diff_over_contrast']:.3f} x fibre contrast, "
          f"correlation {out[e]['corr_with_30s']:.3f}")
json.dump(out, open(f"{rd}/exposure_vs_30s_{suffix}.json", "w", encoding="utf-8"), indent=1)
