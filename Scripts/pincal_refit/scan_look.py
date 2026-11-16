import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = os.path.join(os.environ.get("PLENO_DATA_DIR", "data"), "Data", "250905_Plenoptic_Scan_Glassfiber_Cube_Al0p5mm")
OUT = os.path.dirname(os.path.abspath(__file__))
fs = sorted(glob.glob(os.path.join(D, "ADVACAM_LOG", "*.poslog")))
a = np.load(os.path.join(OUT, "scan250905_motors.npy"))
stems = [os.path.basename(f)[:-7] for f in fs]
sel = np.where((a[:, 0] == 130) & (a[:, 4] == 0))[0]
print(len(sel))
fig, axs = plt.subplots(3, 8, figsize=(20, 8))
for ax, i in zip(axs.flat, sel):
    im = np.loadtxt(os.path.join(D, stems[i] + "_Event.txt"))
    ax.imshow(im, cmap="gray", vmin=0, vmax=np.percentile(im, 99.5))
    ax.set_title(f"{i} ys={a[i,1]:g} yd={a[i,3]:g}\nmed {np.median(im):.0f}", fontsize=8)
    ax.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "scan_look.png"), dpi=50)
