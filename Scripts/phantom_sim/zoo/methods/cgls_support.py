"""Method 3: early-stopped CGLS on the sample support, no prior. The iteration count is the regulariser.

params: n_iter (int, default 25), support (bool, default True)
"""
from phantom_sim.fastrecon import Monitor, solve_cg


def run(P, params, smoke):
    n_iter = 2 if smoke else int(params.get("n_iter", 25))
    mon = Monitor(lambda x: 0.0, dx_tols=(), obj_tols=(), keep_oracle=False)
    x = solve_cg(P.A, P.b, mon, n_iter=n_iter, w=(0.0, 0.0, 0.0), stop_when_done=False,
                 support=P.support if params.get("support", True) else None)
    return {"x": x, "info": {"n_iter": n_iter}, "history": mon.hist}
