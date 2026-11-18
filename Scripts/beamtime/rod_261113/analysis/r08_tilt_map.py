"""Local fibre inclination from the lateral shift of the texture between two xy slices dz apart:
tilt = atan(|shift| / dz) per 0.16 mm patch (phase correlation, upsample 10). Bar (run 3 recon slices
-0.237 and +0.243 mm, 5 um voxels) vs the 260703 cube (slices 240 voxels = 0.48 mm apart, 2 um voxels).
Also reports peak correlation per patch (low = pattern not followed, e.g. tilt beyond the view range)."""
import os
import sys

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

pt, R, run = sys.argv[1], sys.argv[2], sys.argv[3]


def tilt_map(a, b, dz_mm, pix_mm, patch, mask=None):
    hp = lambda v: ndi.gaussian_filter(v, 0.7) - ndi.gaussian_filter(v, 30e-3 / pix_mm)  # noqa: E731
    a, b = hp(a), hp(b)
    n0, n1 = a.shape[0] // patch, a.shape[1] // patch
    T = np.full((n0, n1), np.nan)
    C = np.full((n0, n1), np.nan)
    for i in range(n0):
        for j in range(n1):
            sl = (slice(i * patch, (i + 1) * patch), slice(j * patch, (j + 1) * patch))
            if mask is not None and mask[sl].mean() < 0.95:
                continue
            pa, pb = a[sl], b[sl]
            s, _, _ = phase_cross_correlation(pa, pb, upsample_factor=10, normalization=None)
            sb = ndi.shift(pb, s, order=1)
            C[i, j] = np.corrcoef(pa.ravel(), sb.ravel())[0, 1]
            T[i, j] = np.degrees(np.arctan(np.hypot(*s) * pix_mm / dz_mm))
    return T, C


sl = np.load(os.path.join(R, run, "slices.npz"))
zs = sl["zs"]
m = ndi.binary_erosion(np.load(os.path.join(R, run, "mask_pass2.npy")).astype(bool), iterations=8)
Tb, Cb = tilt_map(sl[f"xy_{zs[1]}"].astype(np.float32), sl[f"xy_{zs[3]}"].astype(np.float32),
                  float(sl["depth_mm"][3] - sl["depth_mm"][1]), 0.005, 32, m)
obj = torch.load(pt, map_location="cpu", weights_only=False)  # the project's own 260703 recon
vol = obj["tensor"].squeeze().float().numpy()
nz = vol.shape[0]
k0 = nz // 2 - 120
ca, cb = vol[k0, 160:480, 160:480], vol[k0 + 240, 160:480, 160:480]  # cube interior
Tc, Cc = tilt_map(ca, cb, 0.48, 0.002, 80, None)
for name, T, C in (("bar run 3 V0", Tb, Cb), ("260703 cube", Tc, Cc)):
    t, c = T[np.isfinite(T)], C[np.isfinite(C)]
    good = (C > 0.3)[np.isfinite(C)]
    print(f"{name}: {t.size} patches, tilt median {np.median(t):.1f} deg, IQR {np.percentile(t, 25):.1f}-"
          f"{np.percentile(t, 75):.1f}, frac > 9.6 deg {np.mean(t > 9.6):.2f}; match corr median {np.median(c):.2f}, "
          f"frac corr > 0.3 {good.mean():.2f}")
fig, ax = plt.subplots(2, 2, figsize=(11, 10))
for r_, (name, T, C) in enumerate((("bar run 3 V0 (0.16 mm patches)", Tb, Cb), ("260703 cube (0.16 mm patches)", Tc, Cc))):
    im = ax[r_, 0].imshow(T, cmap="magma", vmin=0, vmax=25)
    ax[r_, 0].set_title(f"{name}: inclination (deg)")
    plt.colorbar(im, ax=ax[r_, 0])
    im = ax[r_, 1].imshow(C, cmap="viridis", vmin=0, vmax=1)
    ax[r_, 1].set_title("pattern match corr after shift")
    plt.colorbar(im, ax=ax[r_, 1])
fig.tight_layout()
out = os.path.join(R, f"tilt_map_{run}.png")
fig.savefig(out, dpi=80)
print(out)
