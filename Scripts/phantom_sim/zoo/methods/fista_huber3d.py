"""Method 5: projected FISTA on mean((Ax-b)^2) + w * mean(sqrt(gz^2+gy^2+gx^2+eps^2)-eps), x>=0, support.

Isotropic 3D smoothed TV (forward differences); z differences only between slices inside zr (no penalty across the
sample entry / exit faces). Normaliser nz*(ny-1)*(nx-1) (as fastrecon.huber_xy).

Scale: same force matching as m04 (|grad| >> eps: per-voxel force w/N; squared penalty 2*w_sq*d/N at the
fibre/resin contrast d ~ 6e-4 -> w_sq 5e3..5e4 ~ w 6..60). Because this term also acts on the fibre edges in XY
(which we want to keep sharp and round) the medium is put one notch lower than m04: w = 10; lo 1, hi 100.
eps: 3e-5 (med), 1e-5, 1e-4. Lipschitz of the reg: 12*w/(eps*N).

params: w (10), eps (3e-5), n_iter (150), n_warm (15), obj_tol (1e-4), min_it (20), n_power (10)
"""
from phantom_sim.zoo.methods._fista_common import charb_3d, run_generic


def run(P, params, smoke):
    w = float(params.get("w", 10.0))
    eps = float(params.get("eps", 3e-5))
    return run_generic(P, params, smoke, [charb_3d(w, eps, P.zr)], "huber3d", extra_info={"w": w, "eps": eps})
