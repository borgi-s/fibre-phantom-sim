"""Method 4: projected FISTA on mean((Ax-b)^2) + wz * mean(sqrt(dz^2+eps^2)-eps), x>=0, support; z pairs in zr only.

Edge-preserving (near-L1) TV along the fibre axis only: unlike the squared z penalty it costs a tilted fibre edge
the same total variation whether the edge moves in one step or is smeared, so there is no incentive to smear
slightly tilted fibres sideways.

Scale (data term = mean over sinogram pixels, sigma2_est ~4.6e-4; reg = mean over (nz-1)*ny*nx z pairs):
for |dz| >> eps the gradient per difference is wz/N, the squared penalty gives 2*w_sq*|dz|/N. Matching them at the
fibre/resin contrast |dz| ~ 6e-4: wz = 2*w_sq*6e-4 -> w_sq 5e3..5e4 corresponds to wz ~6..60 (value matching,
wz = w_sq*6e-4, gives 3..30). Medium wz = 20 (~ w_sq 1.7e4 by force, 3.3e4 by value); lo 2, hi 200.
eps: 3e-5 (med) = 1/20 of the fibre contrast, ~noise level of z differences; 1e-5 / 1e-4.
Lipschitz of the reg term: 4*wz/(eps*N).

params: wz (20), eps (3e-5), n_iter (150), n_warm (15 CG it, wz 5e3, support), obj_tol (1e-4 plateau stop),
        min_it (20), n_power (10)
"""
from phantom_sim.zoo.methods._fista_common import charb_z, run_generic


def run(P, params, smoke):
    wz = float(params.get("wz", 20.0))
    eps = float(params.get("eps", 3e-5))
    return run_generic(P, params, smoke, [charb_z(wz, eps, P.zr)], "l1tvz", extra_info={"wz": wz, "eps": eps})
