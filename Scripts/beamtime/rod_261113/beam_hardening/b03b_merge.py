"""Sum the per-volume partial outputs of b03_reduce.py (bins_V0.npz ... ) into bins.npz, air.npz, pixmaps.npz."""
import os

import numpy as np

RED = os.path.join(os.environ.get("ROD261113_ROOT", os.getcwd()), "beam_hardening", "red")
for base in ("bins", "air", "pixmaps"):
    parts = [os.path.join(RED, f"{base}_V{i}.npz") for i in range(4)]
    out = None
    for p in parts:
        d = dict(np.load(p))
        if out is None:
            out = d
        else:
            for k, v in d.items():
                if k not in ("edges", "lcls"):
                    out[k] = out[k] + v
    np.savez(os.path.join(RED, base + ".npz"), **out)
    for p in parts:
        os.remove(p)
    print("merged", base)
