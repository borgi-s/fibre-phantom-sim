"""Method 1: the paper's Adam recipe (reference family).

Objective  mean((Ax-b)^2) + tvz * mean(diff_z(x)^2)  (squared-L2 along the fibre / beam axis, dim 0, over the whole
volume, no support), Adam from x=0, ReduceLROnPlateau(factor 0.5, patience 5, threshold 1e-6, cooldown 5) on the
objective, clamp to [0, 100] after every step. Same as run_plenoptic_dose.reconstruct via fastrecon.solve_adam.

params: tvz (default 5e3), n_iter (default 200), lr (default 2e-4)
"""
from phantom_sim.fastrecon import Monitor, solve_adam


def run(P, params, smoke):
    tvz = float(params.get("tvz", 5e3))
    n_iter = 3 if smoke else int(params.get("n_iter", 200))
    lr = float(params.get("lr", 2e-4))
    mon = Monitor(lambda x: 0.0, dx_tols=(), obj_tols=(), keep_oracle=False)
    x = solve_adam(P.A, P.b, mon, n_iter=n_iter, w=(tvz, 0.0, 0.0), lower=0.0, upper=100.0, lr=lr,
                   patience=5, cooldown=5, stop_when_done=False)
    mon.snaps.clear()
    return {"x": x, "info": {"n_iter": n_iter, "tvz": tvz, "lr": lr}, "history": mon.hist}
