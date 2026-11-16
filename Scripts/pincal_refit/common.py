import glob, os
import numpy as np

D = os.path.join(os.environ.get("PLENO_DATA_DIR", "data"), "Calibration", "260507_Geometry_Pin")
OUT = os.path.dirname(os.path.abspath(__file__))
PIX = 0.055


def load_frames():
    ev = sorted(glob.glob(os.path.join(D, "*_Event.txt")))
    frames = []
    for i, f in enumerate(ev, 1):
        stem = os.path.basename(f).replace("_Event.txt", "")
        mot = {}
        with open(os.path.join(D, "ADVACAM_LOG", stem + ".poslog"), encoding="utf-8", errors="replace") as fh:
            for line in fh:
                p = line.split()
                if len(p) == 3:
                    try:
                        mot[p[0]] = float(p[1])
                    except ValueError:
                        pass
        img = np.loadtxt(f, dtype=float)
        frames.append(dict(idx=i, stem=stem, img=img, **{k: mot[k] for k in ["xs", "ys", "zs", "yd", "zd", "xd"]}))
    return frames
