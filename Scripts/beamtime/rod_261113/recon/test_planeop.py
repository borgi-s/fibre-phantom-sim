"""Check PlaneStack against ASTRA (one thin slab at several depths) and its adjointness. Cluster, CUDA."""
import os
import sys

import numpy as np
from scipy import ndimage as ndi
import matplotlib  # before torch

matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from recon_rod261113 import PlaneStack  # noqa: E402
from phantom_sim.run_plenoptic_longrod import cone_vectors_mm, make_op, free_op  # noqa: E402

geo = np.array([[2.0 * (iy - 10), 2.0 * (iz - 10), 19.0 * (iy - 10), 19.0 * (iz - 10)]
                for iz in range(21) for iy in range(21)], np.float64)
vecs = cone_vectors_mm(geo, 1124.46, 9.5, 0.055)
rng = np.random.default_rng(0)
for p_um, d in ((10.0, -8.0), (5.0, -8.0), (5.0, 10.0), (5.0, 0.7)):
    p = p_um / 1000.0
    n = int(round(1.7 / p))
    img = ndi.gaussian_filter(rng.normal(size=(n, n)), 1.5).astype(np.float32)
    img[: n // 10] = 0
    x = torch.tensor(img, device="cuda")[None]
    dz = 0.02
    Ap = PlaneStack(vecs, np.array([d]), dz, n, p)
    yp = Ap(x)
    Aa = make_op(vecs, (1, n, n), (dz, p, p), d - dz / 2, 256)
    ya = Aa(x.contiguous())
    a, b = yp.flatten().double(), ya.flatten().double()
    corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    ratio = float((a * b).sum() / (b * b).sum())
    r = torch.randn_like(yp)
    lhs = float((Ap(x) * r).sum())
    rhs = float((x * Ap.T(r)).sum())
    print(f"p {p_um} um, depth {d}: corr plane vs ASTRA {corr:.5f}, scale {ratio:.4f}; adjoint <Ax,y>/<x,ATy> {lhs / rhs:.6f}",
          flush=True)
    free_op(Aa)
