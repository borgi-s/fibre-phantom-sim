"""Cross-volume comparison for run 3 (refocus stacks V0..V3).

1. Same-depth comparison (d1 = d2): phase correlation of high-pass slices, NCC after alignment.
2. Depth-matched search: slice V_{k+1}(d1) against V_k(d2) for all d2, after rescaling V_k(d2)
   by M'(d2)/M'(d1) about the principal point (127.5, 127.5) so both are in the same physical
   lateral scale. If the rod moved +3.75 mm downstream between volumes and depth + = towards the
   detector, the best match is at d2 = d1 - 3.75 mm.
3. Outline (low-pass gradient) shifts between focal slices = rod lateral shift at the fixed focal plane.

Usage: python -I s06_cross_volume.py OUTDIR
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

OUT = sys.argv[1]
NPY = os.path.join(OUT, "npy")
VOLS = ["V0", "V1", "V2", "V3"]
rm = json.load(open(os.path.join(NPY, "refocus_meta.json"), encoding="utf-8"))
depths = np.array(rm["depths_mm"])
Mp = np.array(rm["Mp"])
PXUM = rm["px_um_at_focus"]
ST = {v: np.load(os.path.join(NPY, f"stackhalves_{v}.npy")).astype(np.float32).mean(0) for v in VOLS}
R0 = 127.5
C = slice(48, 208)  # 160 px phase-correlation window
ROI = (slice(64, 192), slice(64, 192))
win = np.outer(np.hanning(160), np.hanning(160))


def idx(d):
    return int(np.argmin(np.abs(depths - d)))


def hp(img, s=4.0):
    return img - ndi.gaussian_filter(img, s)


def zoom_about(img, f):
    r = np.arange(256, dtype=np.float64)
    rr, cc = np.meshgrid(R0 + (r - R0) * f, R0 + (r - R0) * f, indexing="ij")
    return ndi.map_coordinates(img, [rr, cc], order=1, mode="nearest")


def phasecorr(a, b):
    """Shift s such that ndi.shift(b, s) ~ a (on the central window)."""
    A = np.fft.fft2((a[C, C] - a[C, C].mean()) * win)
    B = np.fft.fft2((b[C, C] - b[C, C].mean()) * win)
    Rr = A * np.conj(B)
    Rr /= np.maximum(np.abs(Rr), 1e-12)
    r = np.fft.ifft2(Rr).real
    p = np.unravel_index(np.argmax(r), r.shape)
    s = []
    for ax in range(2):
        i = p[ax]
        n = r.shape[ax]
        idxm = list(p); idxp = list(p)
        idxm[ax] = (i - 1) % n; idxp[ax] = (i + 1) % n
        ym, y0, yp = r[tuple(idxm)], r[p], r[tuple(idxp)]
        den = ym - 2 * y0 + yp
        frac = 0.5 * (ym - yp) / den if den != 0 else 0.0
        v = i + frac
        if v > n / 2:
            v -= n
        s.append(v)
    return np.array(s), float(r.max())


def ncc(a, b):
    a = a[ROI].ravel(); b = b[ROI].ravel()
    a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
    return float((a * b).mean())


def match(a_img, b_img):
    """Align b onto a by phase correlation of the high-pass images; return shift, NCC (high-pass)."""
    ha, hb = hp(a_img), hp(b_img)
    s, pk = phasecorr(ha, hb)
    hb_s = ndi.shift(hb, s, order=1)
    return s, ncc(ha, hb_s), pk


res = {"grey": {}, "same_depth": {}, "depth_match": {}, "outline_shift": {}}
j0 = idx(0.0)
for v in VOLS:
    s = ST[v]
    res["grey"][v] = dict(focal_roi_mean=float(s[j0][ROI].mean()), focal_roi_p5=float(np.percentile(s[j0][ROI], 5)),
                          focal_roi_p95=float(np.percentile(s[j0][ROI], 95)),
                          lineint_mean_all_views_roi=float(np.load(os.path.join(NPY, f"lineint_mean_{v}.npy"))[ROI].mean()),
                          central_view_roi=float(np.load(os.path.join(NPY, f"lineint_centre_{v}.npy"))[ROI].mean()))

pairs = [("V0", "V1"), ("V1", "V2"), ("V2", "V3"), ("V0", "V2"), ("V1", "V3"), ("V0", "V3")]
dref = 0.5  # avoid exactly d = 0 (detector fixed pattern adds coherently there)
for a, b in pairs:
    sh, nc, pk = match(ST[b][idx(dref)], ST[a][idx(dref)])
    # outline: gradient magnitude of the smoothed focal slice
    ga = ndi.gaussian_gradient_magnitude(ST[b][idx(dref)], 3)
    gb = ndi.gaussian_gradient_magnitude(ST[a][idx(dref)], 3)
    so, po = phasecorr(ga, gb)
    res["same_depth"][f"{a}->{b}"] = dict(shift_px=sh.tolist(), shift_um=(sh * PXUM).tolist(), ncc_hp=nc, pc_peak=pk)
    res["outline_shift"][f"{a}->{b}"] = dict(shift_px=so.tolist(), shift_um=(so * PXUM).tolist(), pc_peak=po)

# depth-matched search for consecutive pairs (and 2-step pairs where in range)
d1s = [-1.5, -0.75, 0.5, 1.25, 2.0]
curves = {}
for a, b, nstep in [("V0", "V1", 1), ("V1", "V2", 1), ("V2", "V3", 1), ("V0", "V2", 2), ("V1", "V3", 2)]:
    out = {}
    for d1 in d1s:
        j1 = idx(d1)
        A1 = ST[b][j1]
        ncs, shs = [], []
        for j2 in range(len(depths)):
            Bz = zoom_about(ST[a][j2], Mp[j2] / Mp[j1])
            s, nc, _ = match(A1, Bz)
            ncs.append(nc); shs.append(s.tolist())
        ncs = np.array(ncs)
        jb = int(np.argmax(ncs))
        # parabolic refinement of the peak depth
        if 0 < jb < len(ncs) - 1:
            ym, y0, yp = ncs[jb - 1], ncs[jb], ncs[jb + 1]
            den = ym - 2 * y0 + yp
            dfrac = 0.5 * (ym - yp) / den if den != 0 else 0.0
        else:
            dfrac = 0.0
        dbest = float(depths[jb] + dfrac * (depths[1] - depths[0]))
        out[str(d1)] = dict(d2_best=dbest, offset_mm=dbest - d1, ncc_best=float(ncs[jb]), shift_px_at_best=shs[jb],
                            shift_um_at_best=[x * PXUM for x in shs[jb]],
                            ncc_same_depth=float(ncs[j1]), expected_offset_mm=-3.75 * nstep)
        curves[(a, b, d1)] = ncs
    offs = [o["offset_mm"] for o in out.values() if -6 < o["d2_best"] < 6]
    res["depth_match"][f"{a}->{b}"] = dict(per_d1=out, mean_offset_mm=float(np.mean(offs)) if offs else None,
                                           std_offset_mm=float(np.std(offs)) if offs else None)
    print(a, b, json.dumps(res["depth_match"][f"{a}->{b}"]["mean_offset_mm"]), flush=True)

json.dump(res, open(os.path.join(OUT, "cross_volume.json"), "w", encoding="utf-8"), indent=1)

# ---- fig30: NCC vs d2 curves
fig, ax = plt.subplots(1, 5, figsize=(24, 4.6), sharey=True)
for i, (a, b, nstep) in enumerate([("V0", "V1", 1), ("V1", "V2", 1), ("V2", "V3", 1), ("V0", "V2", 2), ("V1", "V3", 2)]):
    for d1 in d1s:
        ax[i].plot(depths, curves[(a, b, d1)], label=f"{b}(d1={d1:+g})")
        ax[i].axvline(d1 - 3.75 * nstep, color="k", lw=0.5, ls=":")
    ax[i].set_title(f"NCC: {b}(d1) vs {a}(d2), rescaled")
    ax[i].set_xlabel(f"d2 in {a}, mm (dotted: d1 - {3.75 * nstep:g})")
    ax[i].grid(alpha=0.3)
ax[0].set_ylabel("NCC of high-pass slices after phase-corr alignment")
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig30_depth_match_curves.png"), dpi=100); plt.close(fig)

# ---- fig31: visual: V_{k+1}(0.5) vs V_k(0.5) vs V_k(best) for consecutive pairs
fig, ax = plt.subplots(3, 3, figsize=(15, 15))
for i, (a, b) in enumerate([("V0", "V1"), ("V1", "V2"), ("V2", "V3")]):
    o = res["depth_match"][f"{a}->{b}"]["per_d1"]["0.5"]
    j1 = idx(0.5); j2 = idx(o["d2_best"])
    A1 = hp(ST[b][j1])
    Bs = hp(ST[a][j1])
    sh, _, _ = match(ST[b][j1], ST[a][j1])
    Bs = ndi.shift(Bs, sh, order=1)
    Bz = zoom_about(ST[a][j2], Mp[j2] / Mp[j1])
    shz, _, _ = match(ST[b][j1], Bz)
    Bz = ndi.shift(hp(Bz), shz, order=1)
    for k, (im, t) in enumerate([(A1, f"{b} d=+0.5"), (Bs, f"{a} d=+0.5 (same depth, aligned) NCC {ncc(A1, Bs):.2f}"),
                                  (Bz, f"{a} d={depths[j2]:+.2f} (best match, rescaled, aligned) NCC {ncc(A1, Bz):.2f}")]):
        vv = np.percentile(np.abs(im[ROI]), 99)
        ax[i, k].imshow(im[40:216, 40:216], cmap="gray", vmin=-vv, vmax=vv)
        ax[i, k].set_title(t, fontsize=10)
        ax[i, k].axis("off")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig31_depth_match_visual.png"), dpi=80); plt.close(fig)
print(json.dumps({k: res[k] for k in ("grey", "same_depth", "outline_shift")}, indent=1))
