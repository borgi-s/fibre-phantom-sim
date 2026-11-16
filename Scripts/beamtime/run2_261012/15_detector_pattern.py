"""Estimate the detector-fixed pattern (pixel offsets that survive flat-fielding).

A pixel offset that is the same in every view focuses into a sharp dot at the commanded
plane, where the sample also stays still on the detector. Inside one tile the two cannot be
told apart, but between tiles the sample moves by 187 px while a detector defect stays put.
So: mean absorption image per tile -> per-pixel median of the 4 tile means -> keep only the
fine-scale part (minus a 5 px Gaussian) -> soft-threshold at 3 noise sigma.
Writes fixed_pattern_e<EE>.npy and a figure.
usage: 15_detector_pattern.py <npy dir> <exp> <fig.png>
"""
import sys

import numpy as np
from scipy import ndimage as ndi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fixed_pattern(means, sigma=5.0, k=3.0):
    """means: (n_tiles, 256, 256) mean absorption per tile."""
    med = np.median(means, axis=0)
    hp = med - ndi.gaussian_filter(med, sigma)
    s = 1.4826 * np.median(np.abs(hp))
    return np.sign(hp) * np.clip(np.abs(hp) - k * s, 0, None), hp, s


if __name__ == "__main__":
    D, exp, fig = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    F = np.load(f"{D}/flats.npy").astype(np.float32)
    bad = np.load(f"{D}/badpix.npy")
    means = []
    for t in (1, 2, 3, 4):
        P = np.load(f"{D}/proj_Proj_T{t}_e{exp:02d}.npy").astype(np.float32)
        A = -np.log(np.clip(P / np.clip(F * exp / 30.0, 0.1, None), 1e-3, None))
        m = A.mean(axis=(0, 1))
        m[bad] = (ndi.gaussian_filter(np.where(bad, 0, m), 1.5) / np.maximum(ndi.gaussian_filter((~bad).astype(np.float32), 1.5), 1e-6))[bad]  # fill from good neighbours (bad clusters up to 7 px)
        means.append(m)
    means = np.array(means)
    fp, hp, s = fixed_pattern(means)
    np.save(f"{D}/fixed_pattern_e{exp:02d}.npy", fp.astype(np.float32))
    n = int((fp != 0).sum())
    print(f"noise sigma of the pattern {s:.5f}; pixels kept {n}; max |offset| {np.abs(fp).max():.4f}; "
          f"sum |offset| {np.abs(fp).sum():.3f}")
    big = np.argsort(-np.abs(fp).ravel())[:10]
    for i in big:
        r, c = divmod(int(i), 256)
        print(f"  row {r} col {c}: {fp[r, c]:+.4f}")
    f, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(means[0], cmap="gray"); ax[0].set_title("tile 1 mean of 441 views (sample mostly washed out)")
    lim = 6 * s
    ax[1].imshow(hp, cmap="RdBu_r", vmin=-lim, vmax=lim); ax[1].set_title("fine-scale part of the 4-tile median")
    ax[2].imshow(fp, cmap="RdBu_r", vmin=-lim, vmax=lim); ax[2].set_title(f"pattern subtracted ({n} pixels above 3 sigma)")
    plt.tight_layout(); plt.savefig(fig, dpi=70)
