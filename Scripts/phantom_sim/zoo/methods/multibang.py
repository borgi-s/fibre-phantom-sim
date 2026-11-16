"""Method 8: soft multi-level (multibang) prior, NOT a box.

    mean((A x - b)^2) + tvz * sum_{zr}(diff_z x)^2 / N_z
        + w_mb * mean_{support}( 1 - sum_c exp(-((x - c) / (2 width))^2) )

centres c = {resin, fibre} (+ 0 for voids if include_void) are the Otsu class medians of a first pass (n_cg CG
iterations on the support, w = (tvz, 0, 0), zr), measured on a few XY slices (realstats.slice_stats).
Non-convex: proximal FISTA (x >= 0, x = 0 outside the support, gradient restart), step 1/L with L = data + tvz
Lipschitz constants; the separable prior enters through its voxel-wise prox (15 inner gradient steps from the
gradient-step point, i.e. the local minimiser next to it), so a strong prior does not shrink the data step.
Warm-started from the first pass.

Scale: the objective is per-pixel mean squared residual ~ sigma2 = P.sigma2_est (~4.6e-4) per sinogram pixel at
the noise level. Writing the data term as (2 sigma2 / M) * sum r^2 / (2 sigma2) (nats), a prior worth `lam` nats
per support voxel is  w_mb = lam * 2 sigma2 * N_s / M  (M sinogram pixels, N_s support voxels). lam is the
parameter; width_rel = width / (fibre - resin).

params: lam (1.0), width_rel (0.18), include_void (False), tvz (5e3), n_cg (16), n_iter (80), n_power (10)
"""
import numpy as np
import torch

from phantom_sim.fastrecon import n_diffs
from phantom_sim.zoo.methods.posref import cg_start, fista, masked_norm_sq


def class_centres(x, zr, n_slices=5):
    from phantom_sim.realstats import sample_mask, slice_stats
    z0, z1 = zr
    zs = [int(round(z0 + f * (z1 - z0))) for f in np.linspace(0.2, 0.8, n_slices)]
    mask = sample_mask(x[zs[len(zs) // 2]].cpu().numpy())
    rows = [slice_stats(x[z].cpu().numpy(), mask) for z in zs]
    return float(np.median([r["resin"] for r in rows])), float(np.median([r["fibre"] for r in rows])), zs


class MultibangPrior:
    def __init__(self, S, centres, width, w, chunk=40):
        self.S, self.c, self.W, self.w, self.chunk = S, list(centres), float(width), float(w), chunk
        self.Ns = float(S.sum())
        self.L = len(self.c) * self.w / self.Ns / (2.0 * self.W ** 2)

    def __call__(self, y, g):
        """g += w/Ns * S * sum_c e_c u_c / W ; returns w * mean_S(1 - sum_c e_c)."""
        tot = 0.0
        a = self.w / self.Ns / self.W
        for z in range(0, y.shape[0], self.chunk):
            yb = y[z:z + self.chunk]
            sb = self.S[z:z + self.chunk]
            pen = torch.ones_like(yb)
            gb = torch.zeros_like(yb)
            for c in self.c:
                u = (yb - c) / (2.0 * self.W)
                e = torch.exp(-u * u)
                pen.sub_(e)
                gb.add_(e * u)
            tot += float(torch.sum(pen * sb))
            g[z:z + self.chunk].add_(gb.mul_(sb), alpha=a)
        return self.w * tot / self.Ns

    def prox(self, z, t, n_in=15):
        """z <- argmin_v |v - z|^2 / (2 t) + w * mean_S p(v), voxel-wise, by n_in gradient steps from v = z
        (non-convex: the local minimiser next to z). Returns w * mean_S p at the result."""
        a = self.w / self.Ns / self.W
        eta = 1.0 / (1.0 / t + self.L)
        tot = 0.0
        for z0 in range(0, z.shape[0], self.chunk):
            zb = z[z0:z0 + self.chunk]
            sb = self.S[z0:z0 + self.chunk]
            v = zb.clone()
            for k in range(n_in + 1):
                gb = torch.zeros_like(v)
                pen = torch.ones_like(v) if k == n_in else None
                for c in self.c:
                    u = (v - c) / (2.0 * self.W)
                    e = torch.exp(-u * u)
                    gb.add_(e * u)
                    if pen is not None:
                        pen.sub_(e)
                if pen is not None:
                    tot += float(torch.sum(pen * sb))
                    break
                gb.mul_(sb).mul_(a).add_(v - zb, alpha=1.0 / t)
                v.sub_(gb, alpha=eta)
            zb.copy_(v)
        return self.w * tot / self.Ns


def run(P, params, smoke):
    lam = float(params.get("lam", 1.0))
    width_rel = float(params.get("width_rel", 0.18))
    include_void = bool(params.get("include_void", False))
    tvz = float(params.get("tvz", 5e3))
    n_cg = 2 if smoke else int(params.get("n_cg", 16))
    n_iter = 2 if smoke else int(params.get("n_iter", 80))
    n_power = 2 if smoke else int(params.get("n_power", 10))
    A, S = P.A, P.support
    M = float(P.b.numel())
    nz_norm = n_diffs(tuple(int(v) for v in A.vol_shape))[0]

    x, hcg = cg_start(P, n_cg, tvz)
    resin, fibre, zs = class_centres(x, P.zr)
    delta = fibre - resin
    if not delta > 0:
        raise RuntimeError(f"bad class centres resin={resin} fibre={fibre}")
    centres = ([0.0] if include_void else []) + [resin, fibre]
    width = width_rel * delta
    Ns = float(S.sum())
    w_mb = lam * 2.0 * P.sigma2_est * Ns / M
    prior = MultibangPrior(S, centres, width, w_mb)
    norm2 = masked_norm_sq(A, S, n_power) * 1.05
    L_data, L_tv = 2.0 / M * norm2, 8.0 * tvz / nz_norm
    L = L_data + L_tv  # the prior is handled by its (separable) prox, so it does not shrink the data step
    print(f"multibang: centres {centres}, width {width:.3e}, w_mb {w_mb:.3e}, L data {L_data:.3e} tv {L_tv:.3e} "
          f"prior {prior.L:.3e}", flush=True)
    with torch.no_grad():
        g0 = torch.zeros_like(x)
        pen0 = prior(x, g0) / max(w_mb, 1e-30)
        del g0
    hist = {"cg_data_loss": hcg["data_loss"]}
    x = fista(A, P.b, x, n_iter, L, tvz, P.zr, S, hist, prox=prior.prox, tag="mb")
    with torch.no_grad():
        g0 = torch.zeros_like(x)
        pen1 = prior(x, g0) / max(w_mb, 1e-30)
        del g0
    info = {"lam": lam, "width_rel": width_rel, "include_void": include_void, "tvz": tvz, "n_cg": n_cg,
            "n_iter": n_iter, "centres": centres, "resin": resin, "fibre": fibre, "centre_slices": zs,
            "width": width, "w_mb": w_mb, "Ns": Ns, "M": M, "sigma2_est": P.sigma2_est, "L": L, "L_data": L_data,
            "L_tv": L_tv, "L_prior": prior.L, "mean_penalty_start": pen0, "mean_penalty_end": pen1,
            "cg_final_data_loss": hcg["data_loss"][-1] if hcg["data_loss"] else None}
    return {"x": x, "info": info, "history": hist}
