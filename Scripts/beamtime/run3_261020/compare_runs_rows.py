"""Compare beamtime runs with the same recon settings (one row per run; generalised from 18_compare_run1_run2.py).

Rows: run 1, run 2. Columns: middle cross-section, 0.5 mm crop of it, side cut along the beam
vs sample y (the direction of the run-1 tilt), side cut vs sample z. Each run on its own fixed
grey scale (1 to 99.5 percentile inside the cube), since the two runs are different mounts.
usage: compare_runs_rows.py <out.png> <dir1> <label1> [<dir2> <label2> ...]
"""
import json
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]; pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
fig, ax = plt.subplots(len(pairs), 4, figsize=(22, 5.25 * len(pairs)), gridspec_kw={"width_ratios": [1, 1, 1.15, 1.15]})
for row, (rd, lab) in enumerate(pairs):
    s = np.load(f"{rd}/slices.npz")
    j = json.load(open(f"{rd}/summary.json", encoding="utf-8"))
    vox = j["args"]["vox_um"]
    z0, z1 = j["zr"]
    xy = sorted([k for k in s.files if k.startswith("xy_")], key=lambda k: int(k[3:]))
    mid = s[xy[len(xy) // 2]]
    vals = mid[mid != 0]
    lo, hi = np.percentile(vals, [1, 99.5])
    n = mid.shape[0]
    ax[row, 0].imshow(mid, cmap="gray", vmin=lo, vmax=hi, extent=[0, n * vox, n * vox, 0])
    ax[row, 0].set_title(f"{lab}\nmiddle cross-section", fontsize=11)
    ax[row, 0].set_xlabel("sample z (um)"); ax[row, 0].set_ylabel("sample y (um)")
    ax[row, 1].imshow(mid[175:425, 175:425], cmap="gray", vmin=lo, vmax=hi, extent=[350, 850, 850, 350])
    ax[row, 1].set_title("0.5 mm x 0.5 mm crop", fontsize=11)
    for a, k, yl in ((ax[row, 2], "xz_mid", "sample z (um)"), (ax[row, 3], "yz_mid", "sample y (um)")):
        sc = s[k][z0:z1].T
        a.imshow(sc, cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=[0, (z1 - z0) * vox, sc.shape[0] * vox, 0])
        a.set_xlabel("along the beam (um)"); a.set_ylabel(yl)
        a.set_title("side cut along the beam" + (" (tilt direction)" if k == "yz_mid" else ""), fontsize=11)
    st = j["stats"]
    ax[row, 1].text(0, -0.16, f"contrast/noise {st['cnr']:.2f}, fibre fraction {st['fibre_fraction']:.2f}, "
                    f"void-like {st['void_like_fraction']:.3f}, wz {j['wz']:.3g}", transform=ax[row, 1].transAxes, fontsize=10)
fig.suptitle("Same cube, same scan and reconstruction settings (30 s per view, 4 tiles, 2 um voxels). Bright = glass fibre.", fontsize=13)
plt.tight_layout(rect=(0, 0, 1, 0.95))
plt.savefig(out, dpi=70)
print("written", out)
