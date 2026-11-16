"""Method 10: weighted least squares, projected FISTA on mean(W*(Ax-b)^2) + wz*mean(dz^2) [z pairs in zr], x>=0, support.

W = 1/var(-log T) with var(-log(c/f)) ~ 1/c + 1/f  ->  W ~ c*f/(c+f) (c = sample counts, f = matched flat counts,
P.counts()/P.flats()). Normalised to mean 1 (so the data term stays on the same scale as plain LS and the wz values
are comparable with the paper 5e3), floored at w_floor (dead / starved pixels get a small but non-zero weight), then
renormalised to mean 1 again. Lipschitz from a power iteration on A^T W A (tighter than max(W)*||A||^2).

params: w_floor (0.1; 0.01 / 0.5), wz (5e3 paper; 5e2 / 5e4), n_iter (150), n_warm (15 unweighted CG it),
        obj_tol (1e-4), min_it (20), n_power (10)
"""
import torch

from phantom_sim.zoo.methods._fista_common import run_generic, sq_z


def stat_weights(P, w_floor):
    c = P.counts().float()
    f = P.flats().float()
    W = torch.nan_to_num(c * f / (c + f).clamp_(min=1e-6), nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
    del c, f
    W.div_(W.mean())
    st = {"W_raw_min": float(W.min()), "W_raw_max": float(W.max()),
          "frac_below_floor": float((W < w_floor).float().mean())}
    W.clamp_(min=w_floor)
    W.div_(W.mean())
    st.update({"W_min": float(W.min()), "W_max": float(W.max())})
    torch.cuda.empty_cache()
    return W, st


def run(P, params, smoke):
    wz = float(params.get("wz", 5e3))
    w_floor = float(params.get("w_floor", 0.1))
    W, st = stat_weights(P, w_floor)
    print(f"[wls] weights {st}", flush=True)
    res = run_generic(P, params, smoke, [sq_z(wz, P.zr)], "wls", W=W,
                      extra_info={"wz": wz, "w_floor": w_floor, "weights": st})
    del W
    return res
