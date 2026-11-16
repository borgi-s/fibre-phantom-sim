"""Method 2: SIRT with non-negativity on the sample support.

    x <- clip_{>=0}( x + lam * C * A^T( R * (b - A x) ) ) * S
    R = 1 / (A 1)   (ray sums of a ones volume, in voxel path lengths; 0 for rays with path < r_min, i.e. rays
                     that only graze a corner of the volume and would get a huge weight)
    C = 1 / max(A^T 1, c_rel * median_support(A^T 1))  (column sums, floored so barely-seen voxels cannot blow up)
    S = P.support (x = 0 outside), x0 = 0. No prior: the iteration count is the regulariser.

params: n_iter (default 150), lam (default 1.0), r_min (default 1.0 voxel), c_rel (default 0.05)
"""
import time

import numpy as np
import torch

EPS = 1e-6


def run(P, params, smoke):
    n_iter = 2 if smoke else int(params.get("n_iter", 150))
    lam = float(params.get("lam", 1.0))
    r_min = float(params.get("r_min", 1.0))
    c_rel = float(params.get("c_rel", 0.05))
    A, b, S = P.A, P.b, P.support
    hist = {"iter": [], "time": [], "data_loss": [], "rel_dx": []}
    t0 = time.time()
    with torch.no_grad():
        ones = torch.ones(tuple(int(v) for v in A.vol_shape), device="cuda")
        rs = A(ones)
        del ones
        R = torch.where(rs >= r_min, 1.0 / rs.clamp(min=EPS), torch.zeros_like(rs))
        frac_rays_dropped = float(((rs > EPS) & (rs < r_min)).float().mean())
        del rs
        cs = A.T(torch.ones_like(b))
        c_med = float(torch.median(cs[S > 0]))
        c_floor = max(c_rel * c_med, EPS)
        frac_vox_floored = float(((cs < c_floor) & (S > 0)).float().sum() / S.sum())
        C = 1.0 / cs.clamp_(min=c_floor)
        del cs
        C.mul_(S).mul_(lam)  # fold support and relaxation into the voxel weights
        x = torch.zeros_like(C)
        for it in range(n_iter):
            r = b - A(x)
            dl = float(torch.mean(r * r))
            r.mul_(R)
            u = A.T(r)
            del r
            u.mul_(C)
            x.add_(u).clamp_(min=0.0)
            rel_dx = float(torch.linalg.vector_norm(u)) / max(float(torch.linalg.vector_norm(x)), 1e-12)
            del u
            for k, v in (("iter", it), ("time", time.time() - t0), ("data_loss", dl), ("rel_dx", rel_dx)):
                hist[k].append(float(v))
        r = b - A(x)
        final_dl = float(torch.mean(r * r))
        del r, C, R
        am = np.unravel_index(int(torch.argmax(x)), x.shape)
        q = torch.quantile(x[S > 0][::97].float(), torch.tensor([0.5, 0.99, 0.9999], device="cuda")).tolist()
    return {"x": x, "info": {"n_iter": n_iter, "lam": lam, "r_min": r_min, "c_rel": c_rel,
                             "final_data_loss": final_dl, "sigma2_est": float(P.sigma2_est),
                             "colsum_median": c_med, "frac_rays_dropped": frac_rays_dropped,
                             "frac_vox_floored": frac_vox_floored, "argmax_zyx": [int(v) for v in am],
                             "support_q50_q99_q9999": q}, "history": hist}
