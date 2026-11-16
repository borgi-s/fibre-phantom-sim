"""CG solver adapter to phantom_sim.fastrecon (CG + z penalty + optional support).

NEWER RECIPE, NOT USED IN THE PAPER. It uses the plain (non-oversampled) operators and no
position refinement; the only knobs are solver.wz, solver.n_iter and solver.support
(None, or a path to a 0/1 volume in .npy / .pt form of shape vol_shape). The stopping rule is
the objective-plateau rule of phantom_sim.run_real_multipos ("obj_0.001", else the final
iterate). Needs CUDA + astra. Not exercised by the CPU tests.
"""
from __future__ import annotations


class StackOp:
    """Several plenoptic planes under one volume: sinograms concatenated along dim 1."""

    def __init__(self, ops):
        self.ops = ops
        self.vol_shape = ops[0].vol_shape
        self.n = [int(A.proj_shape[1]) for A in ops]
        self.proj_shape = (ops[0].proj_shape[0], sum(self.n), ops[0].proj_shape[2])

    def __call__(self, x):
        import torch

        return self.ops[0](x) if len(self.ops) == 1 else torch.cat([A(x) for A in self.ops], dim=1)

    def T(self, y):
        if len(self.ops) == 1:
            return self.ops[0].T(y)
        out, i = None, 0
        for A, n in zip(self.ops, self.n):
            v = A.T(y[:, i:i + n].contiguous())
            out = v if out is None else out.add_(v)
            i += n
        return out


def _load_support(path, device):
    import numpy as np
    import torch

    if path is None:
        return None
    if str(path).endswith(".npy"):
        return torch.from_numpy(np.load(path).astype("float32")).to(device)
    obj = torch.load(path, map_location=device)
    return (obj["tensor"] if isinstance(obj, dict) else obj).float()


def run_cg(A_ops, projections, planes, solver_cfg, vol_shape, device="cuda", log=print):
    """Returns dict(x, history). Lists are indexed by plane; only `planes` are used."""
    import torch

    from phantom_sim.fastrecon import Monitor, noise_var_estimate, solve_cg

    A = StackOp([A_ops[i] for i in planes])
    b = torch.cat([projections[i] for i in planes], dim=1).to(device)
    s2est, _ = noise_var_estimate(b)
    log(f"cg: planes {list(planes)}, b {tuple(b.shape)}, noise estimate {s2est:.4g}")
    w = (float(solver_cfg["wz"]), 0.0, 0.0)
    support = _load_support(solver_cfg.get("support"), device)
    mon = Monitor(lambda x: 0.0, sigma2_est=s2est, dx_tols=(3e-3,), obj_tols=(1e-3,), snap_cpu=True,
                  keep_oracle=False)
    solve_cg(A, b, mon, n_iter=int(solver_cfg["n_iter"]), w=w, support=support)
    rule = "obj_0.001" if "obj_0.001" in mon.fired else "final"
    log(f"cg: stopped by rule {rule} at it {mon.fired[rule]['it']}")
    return dict(x=mon.snaps[rule], history=mon.hist, rule=rule)
