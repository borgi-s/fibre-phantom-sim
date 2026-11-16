"""Method 6: projected FISTA on mean((Ax-b)^2) + wz*mean(dz^2) [z pairs in zr] + wxy*mean(sqrt(gy^2+gx^2+eps^2)-eps).

Weak squared z penalty (wz 5e2 / 5e3 med = paper / 5e4) for along-fibre noise, plus an edge-preserving isotropic
Huber-TV in each XY plane (fastrecon.huber_xy, closed-form chunked gradient here) to denoise the cross-section
without blurring the fibre boundaries. eps fixed 3e-5 (1/20 of the 6e-4 fibre/resin contrast).
wxy: force matching as in m04/m05 (wxy ~ 2*w_sq*6e-4 -> 6..60 for w_sq 5e3..5e4); medium 10, lo 1, hi 100.

params: wz (5e3), wxy (10), eps (3e-5), n_iter (150), n_warm (15), obj_tol (1e-4), min_it (20), n_power (10)
"""
from phantom_sim.zoo.methods._fista_common import charb_xy, run_generic, sq_z


def run(P, params, smoke):
    wz = float(params.get("wz", 5e3))
    wxy = float(params.get("wxy", 10.0))
    eps = float(params.get("eps", 3e-5))
    regs = [sq_z(wz, P.zr), charb_xy(wxy, eps)]
    return run_generic(P, params, smoke, regs, "mixed", extra_info={"wz": wz, "wxy": wxy, "eps": eps})
