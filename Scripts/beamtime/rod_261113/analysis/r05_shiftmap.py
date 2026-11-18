import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s = np.load(sys.argv[1]).reshape(21, 21, 2)  # [iz, iy, (row, col)]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
for i, n in enumerate(["row (lab y) shift px", "col (lab z) shift px"]):
    im = ax[i].imshow(s[..., i], cmap="RdBu_r", vmin=-0.6, vmax=0.6); ax[i].set_title(n); ax[i].set_xlabel("iy (yd, inner loop)"); ax[i].set_ylabel("iz (zd, outer loop)")
    plt.colorbar(im, ax=ax[i])
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=80)
print("row-mean of col shift per iz:", np.round(s[..., 1].mean(1), 2).tolist())
print("col-mean of row shift per iy:", np.round(s[..., 0].mean(0), 2).tolist())
