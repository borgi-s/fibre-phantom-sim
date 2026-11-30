"""Motion-blur volumes B1..B3 (261118_plen_crod) vs the stepped, unblurred V0..V3 (261113).

Only B2 (sweep centre bar-up -12.87 mm) overlaps a stepped slab (V1, -12.92 mm); B1 (-14.75) and
B3 (-10.99) fall in the gaps between the 1.2 mm slabs, so they get summary metrics only.

Metrics:
  * core stats from summary.json (CNR, fibre/resin means, resin std) and rms residual
  * bar outline area (mask_pass2) in mm2
  * z_corr_half_vox: lag (voxels along the beam) where the autocorrelation of the fibre band
    (DoG 5/15 um, per slice) inside the eroded bar drops to 0.5. Motion along the beam smears
    tilted structure along z, so blur should lengthen it.
  * B2 vs V1: lateral shift from the band-passed core means, then the z offset that maximises the
    3D band correlation; per-slice band correlation and band std ratio at that alignment.
Figure: matched V1 / B2 slices on one fixed grey scale plus B2 - V1, beam sections, and the
B1 / B3 mid slices on the scale of their nearest stepped volume.

Usage: r16_blur_compare.py <results dir>
"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = sys.argv[1]
RUNS = ["V0_r10_bg17", "V1_final", "V2_final", "V3_final", "B1_final", "B2_final", "B3_final"]
VOX = 5.0  # um


def band(img, lo=5.0, hi=15.0):
    return ndi.gaussian_filter(img, lo / VOX) - ndi.gaussian_filter(img, hi / VOX)


def band3(vol, lo=5.0, hi=15.0):
    s_lo, s_hi = lo / VOX, hi / VOX
    return ndi.gaussian_filter(vol, (0, s_lo, s_lo)) - ndi.gaussian_filter(vol, (0, s_hi, s_hi))


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def load(run):
    d = os.path.join(R, run)
    summ = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
    vol = np.load(os.path.join(d, "recon.npy")).astype(np.float32)
    mask = np.load(os.path.join(d, "mask_pass2.npy")) > 0
    return summ, vol, mask


def core_range(nz):
    return int(0.1 * nz), int(0.9 * nz)


def zcorr_half(vb, ero, k0, k1, maxlag=150):
    x = vb[k0:k1][:, ero]
    x = x - x.mean(1, keepdims=True)
    den = (x * x).sum()
    ac = [1.0]
    for L in range(1, maxlag):
        ac.append(float((x[:-L] * x[L:]).sum() / den * len(x) / (len(x) - L)))
    ac = np.array(ac)
    below = np.flatnonzero(ac < 0.5)
    if below.size == 0:
        return float(maxlag), ac
    i = int(below[0])
    return float(i - 1 + (ac[i - 1] - 0.5) / (ac[i - 1] - ac[i])), ac


res = {}
cache = {}
for run in RUNS:
    summ, vol, mask = load(run)
    nz = vol.shape[0]
    k0, k1 = core_range(nz)
    ero = ndi.binary_erosion(mask, iterations=int(round(40 / VOX)))
    vb = band3(vol)
    zh, ac = zcorr_half(vb, ero, k0, k1)
    st = summ.get("stats_core", {})
    res[run] = {
        "bar_up_mm": summ["args"]["bar_up_mm"],
        "cnr": st.get("cnr"), "fibre_mean": st.get("fibre_mean"), "resin_mean": st.get("resin_mean"),
        "resin_std": st.get("resin_std"),
        "rms_resid": summ.get("pass2", {}).get("rms_resid"),
        "mask_area_mm2": float(mask.sum() * (VOX / 1000) ** 2),
        "band_std": float(vb[k0:k1][:, ero].std()),
        "z_corr_half_vox": zh, "z_corr_half_um": zh * VOX,
        "z_autocorr_first10": [round(v, 3) for v in ac[:10]],
    }
    cache[run] = (vol, vb, mask, ero, k0, k1)
    print(run, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[run].items() if k != "z_autocorr_first10"})

# ---- B2 vs V1: lateral shift, then z offset
vV, bV, mV, eV, k0V, k1V = cache["V1_final"]
vB, bB, mB, eB, k0B, k1B = cache["B2_final"]
mV2 = band(vV[k0V:k1V].mean(0), 5, 40)
mB2 = band(vB[k0B:k1B].mean(0), 5, 40)
sh, _, _ = phase_cross_correlation(mV2, mB2, upsample_factor=10, normalization=None)
bBs = ndi.shift(bB, (0, sh[0], sh[1]), order=1)
vBs = ndi.shift(vB, (0, sh[0], sh[1]), order=1)
reg = eV & (ndi.shift(eB.astype(float), sh, order=0) > 0.5)
nz = vV.shape[0]
scan = {}
for dz in range(-40, 41):
    zv = np.arange(k0V, k1V)
    zb = zv + dz
    ok = (zb >= k0B) & (zb < k1B)
    if ok.sum() < 0.5 * len(zv):
        continue
    scan[dz] = corr(bV[zv[ok]][:, reg], bBs[zb[ok]][:, reg])
best = max(scan, key=scan.get)
zv = np.arange(k0V, k1V)
zb = zv + best
ok = (zb >= k0B) & (zb < k1B)
per_slice = [corr(bV[a][reg], bBs[b][reg]) for a, b in zip(zv[ok], zb[ok])]
ratio = [float(bBs[b][reg].std() / bV[a][reg].std()) for a, b in zip(zv[ok], zb[ok])]
far = [scan[k] for k in scan if abs(k - best) >= 30]
res["B2_vs_V1"] = {
    "lateral_shift_vox": [float(s) for s in sh],
    "best_dz_vox": int(best), "best_dz_mm": best * VOX / 1000,
    "expected_abs_dz_mm_from_bar_up": abs(res["B2_final"]["bar_up_mm"] - res["V1_final"]["bar_up_mm"]),
    "band_corr_3d_best": scan[best], "band_corr_3d_far_offsets_mean": float(np.mean(far)) if far else None,
    "band_corr_per_slice_median": float(np.median(per_slice)),
    "band_corr_per_slice_min_max": [float(min(per_slice)), float(max(per_slice))],
    "band_std_ratio_B2_over_V1_median": float(np.median(ratio)),
    "dz_scan": {int(k): round(v, 4) for k, v in scan.items()},
}
print("B2_vs_V1", {k: v for k, v in res["B2_vs_V1"].items() if k != "dz_scan"})
with open(os.path.join(R, "blur_compare.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)

# ---- figure: V1 vs B2 at the matched depth (one grey scale + difference), beam sections; B1, B3
kv = int((k0V + k1V) // 2)
kb = kv + best
a = vV[kv]
b = vBs[kb]
lo, hi = np.percentile(a[eV], [1, 99.5])
dlim = np.percentile(np.abs((b - a)[reg]), 99)
fig, ax = plt.subplots(3, 4, figsize=(16, 12.5))
ax[0, 0].imshow(a, cmap="gray", vmin=lo, vmax=hi)
ax[0, 0].set_title(f"V1 stepped, slice {kv}")
ax[0, 1].imshow(b, cmap="gray", vmin=lo, vmax=hi)
ax[0, 1].set_title(f"B2 blurred, slice {kb} (dz {best:+d} vox)")
im = ax[0, 2].imshow(np.where(reg, b - a, 0), cmap="RdBu_r", vmin=-dlim, vmax=dlim)
ax[0, 2].set_title("B2 - V1")
fig.colorbar(im, ax=ax[0, 2], fraction=0.046)
c0r, c0c = [int(v) for v in ndi.center_of_mass(eV)]
sl = (slice(c0r - 50, c0r + 50), slice(c0c - 50, c0c + 50))
ax[0, 3].imshow(np.hstack([a[sl], b[sl]]), cmap="gray", vmin=lo, vmax=hi)
ax[0, 3].set_title("0.5 mm crops: V1 | B2")
mid = c0r
ax[1, 0].imshow(vV[:, mid, :], cmap="gray", vmin=lo, vmax=hi, aspect="auto")
ax[1, 0].set_title("V1 beam section (z down)")
ax[1, 1].imshow(vBs[:, mid, :], cmap="gray", vmin=lo, vmax=hi, aspect="auto")
ax[1, 1].set_title("B2 beam section")
ks = sorted(scan)
ax[1, 2].plot([k * VOX for k in ks], [scan[k] for k in ks], "k-")
ax[1, 2].axvline(best * VOX, color="C1")
ax[1, 2].set_xlabel("z offset B2 - V1 (um)")
ax[1, 2].set_ylabel("fibre-band correlation")
for run in RUNS:
    ac = res[run]["z_autocorr_first10"]
    ax[1, 3].plot(np.arange(len(ac)) * VOX, ac, "-" if run.startswith("V") else "--", label=run.split("_")[0])
ax[1, 3].axhline(0.5, color="0.6", lw=0.8)
ax[1, 3].set_xlabel("lag along beam (um)")
ax[1, 3].set_ylabel("band autocorrelation")
ax[1, 3].legend(fontsize=8)
for j, (brun, vrun) in enumerate((("B1_final", "V0_r10_bg17"), ("B3_final", "V2_final"))):
    vb_, _, _, eb_, k0b, k1b = cache[brun]
    vr_, _, _, er_, k0r, k1r = cache[vrun]
    l2, h2 = np.percentile(vr_[(k0r + k1r) // 2][er_], [1, 99.5])
    ax[2, 2 * j].imshow(vr_[(k0r + k1r) // 2], cmap="gray", vmin=l2, vmax=h2)
    ax[2, 2 * j].set_title(f"{vrun.split('_')[0]} mid (bar-up {res[vrun]['bar_up_mm']})")
    ax[2, 2 * j + 1].imshow(vb_[(k0b + k1b) // 2], cmap="gray", vmin=l2, vmax=h2)
    ax[2, 2 * j + 1].set_title(f"{brun.split('_')[0]} mid (bar-up {res[brun]['bar_up_mm']}), same scale")
for a_ in ax.ravel():
    if not a_.get_xlabel():
        a_.set_xticks([])
        a_.set_yticks([])
fig.tight_layout()
out = os.path.join(R, "blur_compare.png")
fig.savefig(out, dpi=70)
print(out)
