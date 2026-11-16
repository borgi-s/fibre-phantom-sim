import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_frames, OUT

fr = load_frames()
np.save(os.path.join(OUT, "stack.npy"), np.stack([f["img"] for f in fr]))
fig, axs = plt.subplots(3, 6, figsize=(18, 9))
for a, f in zip(axs.flat, fr):
    im = f["img"]
    med = np.median(im)
    a.imshow(im, cmap="gray", vmin=0, vmax=np.percentile(im, 99.5))
    a.set_title(f"{f['idx']} xs={f['xs']:g} ys={f['ys']:g} yd={f['yd']:g}\nmed={med:.0f} max={im.max():.0f}", fontsize=8)
    a.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "look.png"), dpi=60)
for f in fr:
    im = f["img"]
    print(f["idx"], "median", np.median(im), "p1", np.percentile(im, 1), "p99", np.percentile(im, 99), "zeros", (im == 0).sum(), "max", im.max())
