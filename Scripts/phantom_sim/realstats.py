"""Registration-free quality statistics for real glass-fibre reconstructions (plenoptic or CT).

The 260703 plenoptic and 260707 CT scans of the same cube cannot be matched voxel by voxel (the sample deformed
between scans and the plenoptic depth placement is blurred), so both are summarised by the same per-slice
statistics inside the sample, and the CT values serve as the reference:

- fibre_frac: Otsu fibre fraction (fibre volume fraction proxy)
- void_frac: fraction of sample pixels darker than half the resin level (a void, or an artefact that looks like one)
- void_near_fibre: the same fraction, restricted to resin pixels within 2 px of a fibre (dark rings / voids round fibres)
- d_med_um: median equivalent diameter of the fibre cross-sections (2 um pixels, connected components)
- resin, fibre: class medians; contrast = (fibre - resin) / fibre
"""
import numpy as np
from scipy import ndimage


def otsu(v, bins=256):
    lo, hi = np.percentile(v, [0.5, 99.5])
    h, e = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    c = 0.5 * (e[1:] + e[:-1])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def sample_mask(slc, erode_px=20):
    """Sample footprint from one slice: smoothed threshold, holes filled, largest component, eroded."""
    s = ndimage.gaussian_filter(np.asarray(slc, np.float32), 4)
    m = s > 0.3 * np.percentile(s, 99)
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=10))
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)
    return ndimage.binary_erosion(m, iterations=erode_px)


def slice_stats(slc, mask, pix_um=2.0):
    a = np.asarray(slc, np.float32)
    v = a[mask]
    thr = otsu(v)
    fib = (a > thr) & mask
    resin = float(np.median(a[mask & ~fib]))
    fibre = float(np.median(a[fib]))
    dark = (a < 0.5 * resin) & mask
    near = ndimage.binary_dilation(fib, iterations=2) & ~fib & mask
    lab, n = ndimage.label(ndimage.binary_opening(fib, iterations=1))
    areas = ndimage.sum(np.ones_like(a), lab, range(1, n + 1)) if n else np.array([0.0])
    areas = areas[(areas >= 7) & (areas <= 400)]  # 3..45 um equivalent diameter
    d_eq = 2 * np.sqrt(areas / np.pi) * pix_um
    return dict(fibre_frac=float(fib.sum() / mask.sum()), void_frac=float(dark.sum() / mask.sum()),
                void_near_fibre=float((dark & near).sum() / max(near.sum(), 1)),
                d_med_um=float(np.median(d_eq)) if d_eq.size else float("nan"), n_fibres=int(d_eq.size),
                resin=resin, fibre=fibre, contrast=(fibre - resin) / max(abs(fibre), 1e-12), thr=thr)


def volume_stats(vol, z_list, mask=None, pix_um=2.0):
    """Mean of slice_stats over the listed slices; mask (2D) from the middle listed slice if not given."""
    if mask is None:
        mask = sample_mask(np.asarray(vol[z_list[len(z_list) // 2]]))
    rows = [slice_stats(np.asarray(vol[z]), mask, pix_um) for z in z_list]
    out = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    out["per_slice"] = rows
    out["mask_px"] = int(mask.sum())
    return out
