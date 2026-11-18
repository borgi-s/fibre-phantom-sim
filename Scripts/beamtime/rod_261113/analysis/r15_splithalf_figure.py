"""Consolidate split-half results and draw the comparison figure (local)."""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()  # folder with splithalf_stageX_raw/ and outputs
RAW = os.path.join(D, "splithalf_stageX_raw")


def lj(f):
    return json.load(open(os.path.join(RAW, f), encoding="utf-8"))


diag = lj("splithalf_stageX_diag.json")
summ = {
    "note": "Split-half (checkerboard view parity) test, run 3 (261113 rod). rho_half = corr of the two half-data "
            "recons in a lateral band, core 60 um inside the walls, depths 15-85 %. Script r06_splithalf.py; "
            "diagnostics r12_splithalf_diag.py, r13_volume_registration.py.",
    "rho_half": {
        "V0_single_r10_bg17": lj("splithalf_V0_r10_bg17_h0.json"),
        "J4_f10_V0": lj("splithalf_J4_f10_h0.json"),
        "J4_f10_V1": lj("splithalf_J4_f10_h0_V1.json"),
        "J4_f10_V2": lj("splithalf_J4_f10_h0_V2.json"),
        "J4_f10_V3": lj("splithalf_J4_f10_h0_V3.json"),
        "V0_single_r9_pl10_f10_reference": lj("splithalf_V0_r9_pl10_f10_h0.json"),
    },
    "V0_single_vs_joint_diagnostics": diag,
    "per_volume_single_vs_joint_registration": lj("splithalf_stageX_volreg.json"),
}
json.dump(summ, open(os.path.join(D, "splithalf_stageX.json"), "w", encoding="utf-8"), indent=1)

c = np.load(os.path.join(RAW, "splithalf_stageX_crops.npz"))
um = 5.0 * 2 * int(c["h"])
ext = [0, um / 1000, 0, um / 1000]  # mm
bands = [c[k + "_band"] for k in ("s0", "s1", "j0", "j1")]
lim = float(np.percentile(np.abs(np.concatenate([b.ravel() for b in bands])), 99))
dlim = lim
fig = plt.figure(figsize=(16, 8.6))
gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06], hspace=0.28, wspace=0.32)
titles = ["single V0, half 0", "single V0, half 1", "joint V0, half 0", "joint V0, half 1"]
for i, (b, t) in enumerate(zip(bands, titles)):
    ax = fig.add_subplot(gs[0, i])
    im = ax.imshow(b, cmap="gray", vmin=-lim, vmax=lim, extent=ext)
    ax.set_title(t, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 4]))
cb.set_label("fibre band (DoG 5/30 um)")
for i, (a, b, t) in enumerate([("s0", "s1", "single: half 0 - half 1"), ("j0", "j1", "joint: half 0 - half 1")]):
    ax = fig.add_subplot(gs[1, i])
    imd = ax.imshow(c[a + "_band"] - c[b + "_band"], cmap="gray", vmin=-dlim, vmax=dlim, extent=ext)
    ax.set_title(t, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    if i == 0:
        ax.plot([0.05, 0.15], [0.05, 0.05], color="w", lw=3)
        ax.text(0.1, 0.08, "100 um", color="w", ha="center", fontsize=9)
sp = diag["spectral"][:5]
per = [r["period_um_mid"] for r in sp]
ax = fig.add_subplot(gs[1, 2])
ax.plot(per, [r["gain_joint_vs_single (Sx/Ss)"] for r in sp], "o-", color="#2a6fdb", lw=2, ms=8)
ax.axhline(1, color="0.6", lw=1)
ax.set_xscale("log"); ax.set_xlabel("lateral period (um)"); ax.set_ylabel("joint / single signal")
ax.set_ylim(0, 1.15); ax.set_title("signal transfer, joint vs single", fontsize=11)
ax.grid(alpha=0.25)
ax = fig.add_subplot(gs[1, 3])
ax.plot(per, [r["snr_single (Ss/Ns)"] for r in sp], "o-", color="#2a6fdb", lw=2, ms=8, label="single")
ax.plot(per, [r["snr_joint (Sj/Nj)"] for r in sp], "s-", color="#d9822b", lw=2, ms=8, label="joint")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("lateral period (um)"); ax.set_ylabel("split-half SNR")
ax.set_title("SNR per period", fontsize=11); ax.legend(frameon=False); ax.grid(alpha=0.25)
r = summ["rho_half"]
fig.suptitle("Split-half, V0 slice %d: fibre-band rho_half single %.3f, joint %.3f"
             % (int(c["k"]), r["V0_single_r10_bg17"]["fibre 5-30 um"]["rho_half"],
                r["J4_f10_V0"]["fibre 5-30 um"]["rho_half"]), fontsize=13)
out = os.path.join(D, "splithalf_stageX.png")
fig.savefig(out, dpi=90, bbox_inches="tight")
print(out, os.path.getsize(out))
