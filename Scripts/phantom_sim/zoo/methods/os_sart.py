"""Method 9: ordered-subsets SART with non-negativity on the sample support.

Subset s (s = 0..n_subsets-1) = projections s, s+n_subsets, s+2 n_subsets, ... of EVERY plane (interleaved, so each
subset spans the whole source grid and all four planes). For each subset, in order:

    x <- clip_{>=0}( x + lam * S * C_s * A_s^T( R_s * (b_s - A_s x) ) )
    R_s = 1 / (A_s 1)    (precomputed, projection-sized; 0 for rays with path < r_min voxels through the volume,
                          i.e. corner-grazing rays that would get a huge weight)
    C_s = 1 / max(A_s^T 1, floor_s)  (recomputed on the fly with one extra subset back-projection: storing n_subsets
                          volumes would not fit; costs ~ +1 BP per epoch). floor_s = c_rel * median_support(A^T 1)
                          * (subset size / total projections), so barely-seen voxels cannot blow up.

x0 = 0, x = 0 outside P.support. One epoch = one pass over all subsets ~ 1 FP + 2 BP of the full data.
params: n_subsets (default 16), n_epochs (default 15), lam (default 1.0), r_min (default 1.0), c_rel (default 0.05)
"""
import time

import numpy as np
import torch

from phantom_sim.zoo.problem import projection_subset

EPS = 1e-6


def _ray_w(rs, r_min):
    return torch.where(rs >= r_min, 1.0 / rs.clamp(min=EPS), torch.zeros_like(rs))


def run(P, params, smoke):
    import astra
    n_sub = int(params.get("n_subsets", 16))
    n_ep = 1 if smoke else int(params.get("n_epochs", 15))
    lam = float(params.get("lam", 1.0))
    r_min = float(params.get("r_min", 1.0))
    c_rel = float(params.get("c_rel", 0.05))
    A, b, S = P.A, P.b, P.support
    vol_shape = tuple(int(v) for v in A.vol_shape)
    hist = {"epoch": [], "time": [], "data_loss": []}
    t0 = time.time()
    subs = []  # per subset: list of (op, b_slice, R_slice) over planes
    created = []
    with torch.no_grad():
        cs_full = A.T(torch.ones_like(b))
        c_med = float(torch.median(cs_full[S > 0]))
        del cs_full
        n_tot = float(sum(A.n))
        ones = torch.ones(vol_shape, device="cuda")
        off = 0
        per_plane = []
        for Ak, nk in zip(A.ops, A.n):
            per_plane.append((Ak, off, nk))
            off += nk
        for s in range(n_sub):
            parts = []
            for Ak, o, nk in per_plane:
                idx = np.arange(s, nk, n_sub)
                if idx.size == 0:
                    continue
                op = projection_subset(Ak, idx.tolist())
                created.append(op)
                bi = b[:, o + idx, :].contiguous()
                Ri = _ray_w(op(ones), r_min)
                parts.append((op, bi, Ri))
            subs.append((parts, max(c_rel * c_med * sum(int(p[1].shape[1]) for p in parts) / n_tot, EPS)))
        del ones
        t_setup = time.time() - t0
        x = torch.zeros(vol_shape, device="cuda")
        n_upd = 0
        try:
            for ep in range(n_ep):
                sub_list = subs[:2] if smoke else subs
                for parts, c_floor in sub_list:
                    u = None
                    cs = None
                    for op, bi, Ri in parts:
                        r = bi - op(x)
                        r.mul_(Ri)
                        v = op.T(r)
                        del r
                        u = v if u is None else u.add_(v)
                        w = op.T(torch.ones_like(bi))
                        cs = w if cs is None else cs.add_(w)
                        del v, w
                    cs = (1.0 / cs.clamp_(min=c_floor)).mul_(S).mul_(lam)
                    u.mul_(cs)
                    del cs
                    x.add_(u).clamp_(min=0.0)
                    del u
                    n_upd += 1
                # end-of-epoch diagnostics (one full FP)
                r = b - A(x)
                dl = float(torch.mean(r * r))
                del r
                hist["epoch"].append(float(ep))
                hist["time"].append(time.time() - t0)
                hist["data_loss"].append(dl)
            am = np.unravel_index(int(torch.argmax(x)), x.shape)
            q = torch.quantile(x[S > 0][::97].float(), torch.tensor([0.5, 0.99, 0.9999], device="cuda")).tolist()
        finally:
            for op in created:
                astra.projector3d.delete(op.projector_id)
    return {"x": x, "info": {"n_subsets": n_sub, "n_epochs": n_ep, "lam": lam, "n_updates": n_upd,
                             "setup_s": t_setup, "sigma2_est": float(P.sigma2_est), "r_min": r_min, "c_rel": c_rel,
                             "colsum_median": c_med, "argmax_zyx": [int(v) for v in am], "support_q50_q99_q9999": q,
                             "subset_sizes": [sum(int(p[1].shape[1]) for p in parts) for parts, _ in subs]},
            "history": hist}
