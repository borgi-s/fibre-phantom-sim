"""Per-volume analysis of the run-3 refocus stacks (shift-and-add, not an iterative recon).

For each of V0..V3: orthogonal central sections, high-pass slices through depth, histograms,
rod outline in the focal slice, split-half noise and fibre-scale SNR, sharpness vs depth,
fixed-pattern check at d = 0, depth correlation length; central-view outline widths.

Usage: python -I s05_per_volume.py OUTDIR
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
PXUM = rm["px_um_at_focus"]  # 5.789 um
j0 = int(np.argmin(np.abs(depths)))
HPS = 4.0  # high-pass sigma (px)
res = {}


def hp(img, s=HPS):
    return img - ndi.gaussian_filter(img, s)


def idx(d):
    return int(np.argmin(np.abs(depths - d)))


ROI = (slice(64, 192), slice(64, 192))  # central 128 x 128 px = 0.74 mm

for v in VOLS:
    H = np.load(os.path.join(NPY, f"stackhalves_{v}.npy")).astype(np.float32)
    st = H.mean(0)
    nz = (H[0] - H[1]) / 2.0  # noise of the full average (independent view halves)
    r = {}
    f0 = st[j0]
    # ---- rod outline in the focal slice
    sm = ndi.gaussian_filter(f0, 3)
    air = np.percentile(sm, 2)
    rod = np.percentile(sm[ROI], 50)
    thr = 0.5 * (air + rod)
    mask = sm > thr
    lab, nl = ndi.label(mask)
    if nl > 1:
        sizes = ndi.sum(mask, lab, range(1, nl + 1))
        mask = lab == (1 + int(np.argmax(sizes)))
    mask = ndi.binary_fill_holes(mask)
    rows = np.where(mask.any(1))[0]
    cols = np.where(mask.any(0))[0]
    cy, cx = ndi.center_of_mass(mask)
    # widths along the central row/col band
    band_r = mask[int(cy) - 20:int(cy) + 20].mean(0) > 0.5
    band_c = mask[:, int(cx) - 20:int(cx) + 20].mean(1) > 0.5
    r["focal_slice"] = dict(
        air_level_p2=float(air), rod_level_p50=float(rod), threshold=float(thr),
        area_px=int(mask.sum()), area_mm2=float(mask.sum() * (PXUM / 1000) ** 2),
        eq_diam_mm=float(2 * np.sqrt(mask.sum() / np.pi) * PXUM / 1000),
        bbox_rows=[int(rows.min()), int(rows.max())], bbox_cols=[int(cols.min()), int(cols.max())],
        width_rows_dir_mm=float(band_c.sum() * PXUM / 1000), width_cols_dir_mm=float(band_r.sum() * PXUM / 1000),
        centroid_rc=[float(cy), float(cx)],
        touches_fov_edge=bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()),
    )
    # ---- noise / SNR at the fibre scale (high-pass), focal slice and +-1 mm
    snr = {}
    for d in (-3.0, -1.0, 0.0, 1.0, 3.0):
        j = idx(d)
        s_hp = hp(st[j])[ROI]
        n_hp = hp(nz[j])[ROI]
        snr[str(d)] = dict(hp_std_total=float(s_hp.std()), hp_std_noise=float(n_hp.std()),
                           snr_hp=float(np.sqrt(max(s_hp.var() - n_hp.var(), 0)) / n_hp.std()),
                           raw_noise_std=float(nz[j][ROI].std()), mean_roi=float(st[j][ROI].mean()))
    r["snr"] = snr
    # contrast rod vs air in the focal slice, relative to the raw noise
    r["rod_air_step_over_noise"] = float((rod - air) / nz[j0][ROI].std())
    # ---- sharpness vs depth and fixed-pattern check
    sharp = np.array([hp(st[j])[ROI].std() for j in range(len(depths))])
    noise_d = np.array([hp(nz[j])[ROI].std() for j in range(len(depths))])
    r["sharp_d0"] = float(sharp[j0])
    r["sharp_d_pm0p05_mean"] = float(0.5 * (sharp[j0 - 1] + sharp[j0 + 1]))
    # pixel-scale fixed pattern: very high frequency (sigma 1) energy at d=0 vs neighbours
    hf = lambda im: float((im - ndi.gaussian_filter(im, 1.0))[ROI].std())
    r["hf_d0"] = hf(st[j0])
    r["hf_neighbours"] = [hf(st[j0 - 1]), hf(st[j0 + 1]), hf(st[j0 - 4]), hf(st[j0 + 4])]
    # depth correlation length of the high-pass pattern around d = 0 (same data, so an upper bound on DOF)
    ref = hp(st[idx(0.5)])[ROI].ravel()
    ref = (ref - ref.mean()) / ref.std()
    cor = []
    for j in range(len(depths)):
        x = hp(st[j])[ROI].ravel()
        x = (x - x.mean()) / x.std()
        cor.append(float((ref * x).mean()))
    cor = np.array(cor)
    jr = idx(0.5)
    above = cor >= 0.5
    lo = jr
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = jr
    while hi < len(cor) - 1 and above[hi + 1]:
        hi += 1
    r["depth_corr_fwhm_mm_at_d0p5"] = float(depths[hi] - depths[lo] + 0.05)
    # radially averaged power spectrum of the focal high-pass ROI (fibre spacing peak?)
    sp = []
    for d in (-1.0, 1.0):
        im = hp(st[idx(d)])[ROI]
        im = (im - im.mean()) * np.outer(np.hanning(128), np.hanning(128))
        P = np.abs(np.fft.fftshift(np.fft.fft2(im))) ** 2
        yy, xx = np.indices(P.shape) - 64
        rr = np.sqrt(yy ** 2 + xx ** 2).astype(int)
        prof = ndi.mean(P, rr, range(0, 64))
        sp.append(prof)
    sp = np.mean(sp, 0)
    f = np.arange(64) / 128.0  # cycles / px
    kmin = 6
    kpk = kmin + int(np.argmax(sp[kmin:] * f[kmin:] ** 2))  # peak of f^2-weighted spectrum
    r["spectrum_peak_period_um"] = float(PXUM / f[kpk]) if f[kpk] > 0 else None
    res[v] = r

    # ---- figure per volume
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(3, 4)
    ext_xy = [0, 256 * PXUM / 1000, 256 * PXUM / 1000, 0]
    dsel = (depths >= -4.5) & (depths <= 4.5)
    a = fig.add_subplot(gs[0, 0])
    a.imshow(f0, cmap="gray", extent=ext_xy, vmin=np.percentile(f0, 1), vmax=np.percentile(f0, 99.5))
    a.contour(np.linspace(0, 256 * PXUM / 1000, 256), np.linspace(0, 256 * PXUM / 1000, 256), mask, [0.5], colors="r", linewidths=0.6)
    a.set_title(f"{v} focal slice d=0 (row=y, col=z), mm; red: outline")
    a = fig.add_subplot(gs[0, 1])
    h0 = hp(st[idx(0.5)])
    vv = np.percentile(np.abs(h0[ROI]), 99)
    a.imshow(h0, cmap="gray", extent=ext_xy, vmin=-vv, vmax=vv)
    a.set_title(f"{v} high-pass (sigma {HPS:g} px), d=+0.5 mm")
    a = fig.add_subplot(gs[0, 2])
    xz = st[dsel][:, 128, :]
    a.imshow(xz, cmap="gray", aspect="auto", extent=[0, 256 * PXUM / 1000, depths[dsel][-1], depths[dsel][0]],
             vmin=np.percentile(xz, 1), vmax=np.percentile(xz, 99.5))
    a.set_xlabel("z (cols), mm"); a.set_ylabel("depth along beam, mm (+ = to detector)")
    a.set_title(f"{v} section row 128 (depth vs z)")
    a = fig.add_subplot(gs[0, 3])
    yz = st[dsel][:, :, 128]
    a.imshow(yz, cmap="gray", aspect="auto", extent=[0, 256 * PXUM / 1000, depths[dsel][-1], depths[dsel][0]],
             vmin=np.percentile(yz, 1), vmax=np.percentile(yz, 99.5))
    a.set_xlabel("y (rows), mm"); a.set_title(f"{v} section col 128 (depth vs y)")
    for i, d in enumerate((-4.0, -2.0, 2.0, 4.0)):
        a = fig.add_subplot(gs[1, i])
        h = hp(st[idx(d)])
        vv = np.percentile(np.abs(h[ROI]), 99)
        a.imshow(h, cmap="gray", extent=ext_xy, vmin=-vv, vmax=vv)
        a.set_title(f"{v} high-pass d={d:+.1f} mm")
    a = fig.add_subplot(gs[2, 0])
    a.hist(f0[mask].ravel(), 200, histtype="step", label="inside outline")
    a.hist(f0[~mask].ravel(), 200, histtype="step", label="outside")
    a.set_xlabel("refocus value (mean -ln T over views)"); a.set_yscale("log"); a.legend(); a.set_title(f"{v} histogram d=0")
    a = fig.add_subplot(gs[2, 1])
    a.plot(depths, sharp, label="high-pass std (signal+noise)")
    a.plot(depths, noise_d, label="high-pass std of noise (split-half)")
    a.set_xlabel("depth mm"); a.set_title(f"{v} sharpness vs depth (ROI 0.74 mm)"); a.legend()
    a = fig.add_subplot(gs[2, 2])
    a.plot(depths, cor)
    a.set_xlabel("depth mm"); a.set_title(f"{v} corr of high-pass slice with d=+0.5"); a.grid(alpha=0.3)
    a = fig.add_subplot(gs[2, 3])
    a.plot(np.arange(256) * PXUM / 1000, f0[128], label="row 128")
    a.plot(np.arange(256) * PXUM / 1000, f0[:, 128], label="col 128")
    a.set_xlabel("mm"); a.set_title(f"{v} focal-slice profiles"); a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig1{VOLS.index(v)}_{v}_overview.png"), dpi=85)
    plt.close(fig)
    print(v, json.dumps(r), flush=True)

# ---- central-view outline widths (line integral of the 0,0 view), 10% / 50% / 90% crossings
cv = {}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for v in VOLS:
    A = np.load(os.path.join(NPY, f"lineint_centre_{v}.npy"))
    out = {}
    for name, prof in (("cols(z)", A[100:160].mean(0)), ("rows(y)", A[:, 100:160].mean(1))):
        p = ndi.gaussian_filter1d(prof, 1.0)
        plateau = np.median(p[100:160])
        base = np.percentile(p, 1)
        cr = {}
        for q in (0.1, 0.5, 0.9):
            t = base + q * (plateau - base)
            # contiguous run above threshold containing the centre pixel
            l = 128
            while l > 0 and p[l - 1] > t:
                l -= 1
            rr_ = 128
            while rr_ < 255 and p[rr_ + 1] > t:
                rr_ += 1
            cr[str(q)] = [int(l), int(rr_), int(rr_ - l + 1)]
        out[name] = dict(plateau=float(plateau), base=float(base), crossings=cr)
        ax[0 if name.startswith("cols") else 1].plot(p, label=v)
    cv[v] = out
for a, t in zip(ax, ("central view, rows 100-160 mean, along cols (z)", "central view, cols 100-160 mean, along rows (y)")):
    a.set_title(t); a.legend(); a.set_xlabel("px"); a.set_ylabel("-ln T")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig20_centralview_profiles.png"), dpi=100); plt.close(fig)
res["central_view"] = cv
json.dump(res, open(os.path.join(OUT, "per_volume.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(cv, indent=1))
