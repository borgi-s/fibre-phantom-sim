"""Method 11: geometry refinement (per-plane depth, detector rotation) alternating with FISTA, optional shifts.

posref (method 7) explains about a third of the data misfit with free per-projection lateral shifts, but free
shifts can also chase model error. Here the geometry itself is refined with a few physical parameters:

  e_k    depth offset of plane k (sample moved e_k voxels away from the source; plane 0 fixed by default, since a
         common depth shift is largely absorbed by the volume)
  theta  in-plane detector rotation (deg; 'global' = one angle for the fixed detector, 'plane' = one per plane;
         a rotation of the scan grid against the pixel axes is the same parameter, the rest goes into the volume)

  x0 = CG on the support (n_cg, squared tvz within zr), with the starting geometry
  repeat n_outer times (step sizes halve each time):
      depth:    for each free plane, data misfit of that plane at e_k - d, e_k, e_k + d with x fixed; parabolic
                minimum (clamped to +-2 d), kept only if it lowers the misfit; projector rebuilt
      rotation: same on theta (all planes for 'global', 4x the projections)
      shifts:   optional posref shift update after the geometry step (shift_model 'none' | 'free' | 'poly0..2',
                smooth_sigma, max_shift_px)
      x = FISTA(corrected data), n_inner iterations warm-started, x >= 0 on the support, squared tvz within zr

Round-1 posref shift maps (zoo 2026-10-07) are 90-96% an affine ramp over the source grid per plane, and the ramp
changes with plane depth: geometry error, not stage jitter. depth_step 48 vox reaches ~+-190 vox in 6 outer
iterations (poslog 250/500/750 vs fitted 171/336/533 differ by up to 217).

params: tvz (5e3), n_outer (6), n_cg (15), n_inner (25), n_power (10),
        refine_depth (true), fix_plane0 (true), depth_step (48 vox), refine_rot (true), rot_mode ('global'),
        rot_step (0.25 deg), shift_model ('none'), smooth_sigma (0), max_shift_px (2.0), whiten (0.5),
        e_start (optional per-plane start depths, e.g. the poslog 0/250/500/750)
"""
import math

import torch

from phantom_sim.fastrecon import n_diffs
from phantom_sim.zoo.methods.posref import (_plane_summary, cg_start, fista, masked_norm_sq, shift_lists,
                                            shift_step)
from phantom_sim.zoo.problem import plane_op


def _plane_slices(npl):
    out, i = [], 0
    for n in npl:
        out.append(slice(i, i + n))
        i += n
    return out


def _misfit_planes(P, x, b, idx, e=None, rot=None):
    """Sum over planes idx of sum((A_i x - b_i)^2) with optional trial geometry (lists e / rot over idx)."""
    import astra
    sl = _plane_slices(P.A.n)
    tot = 0.0
    for j, i in enumerate(idx):
        if e is None and rot is None:
            op, tmp = P.A.ops[i], False
        else:
            op = plane_op(P.e_vox[i] if e is None else e[j], P.rot_deg[i] if rot is None else rot[j], P.ss)
            tmp = True
        r = op(x).sub_(b[:, sl[i], :])
        tot += float(torch.sum(r * r))
        del r
        if tmp:
            astra.projector3d.delete(op.projector_id)
    return tot


def _parabola(fm, f0, fp, d):
    """Offset of the parabola minimum through (-d, fm), (0, f0), (d, fp), clamped to +-2d; best sample if concave."""
    c = fm - 2.0 * f0 + fp
    if c > 0:
        return max(-2.0 * d, min(2.0 * d, 0.5 * d * (fm - fp) / c))
    return (-d, 0.0, d)[min(range(3), key=lambda i: (fm, f0, fp)[i])]


def _line_search(f, p0, d):
    """1D refinement of p around p0 with step d; returns (p, f(p), record)."""
    f0, fm, fp = f(p0), f(p0 - d), f(p0 + d)
    off = _parabola(fm, f0, fp, d)
    best_p, best_f = p0, f0
    for p, v in ((p0 - d, fm), (p0 + d, fp)):
        if v < best_f:
            best_p, best_f = p, v
    if off not in (0.0, -d, d):
        v = f(p0 + off)
        if v < best_f:
            best_p, best_f = p0 + off, v
    return best_p, best_f, {"p0": p0, "d": d, "f": [fm, f0, fp], "p": best_p, "f_best": best_f}


def run(P, params, smoke):
    tvz = float(params.get("tvz", 5e3))
    n_outer = 1 if smoke else int(params.get("n_outer", 6))
    n_cg = 2 if smoke else int(params.get("n_cg", 15))
    n_inner = 2 if smoke else int(params.get("n_inner", 25))
    n_power = 2 if smoke else int(params.get("n_power", 10))
    do_depth = bool(params.get("refine_depth", True))
    fix0 = bool(params.get("fix_plane0", True))
    d_e = float(params.get("depth_step", 48.0))
    do_rot = bool(params.get("refine_rot", True))
    rot_mode = str(params.get("rot_mode", "global"))
    d_r = float(params.get("rot_step", 0.25))
    model = str(params.get("shift_model", "none"))
    sigma = float(params.get("smooth_sigma", 0.0))
    max_shift = float(params.get("max_shift_px", 2.0))
    whiten = float(params.get("whiten", 0.5))
    search = int(math.ceil(max_shift)) + 2
    if params.get("e_start") is not None:
        for i, e in enumerate(params["e_start"]):
            P.set_plane(i, e_vox=float(e))
    geom0 = {"e_vox": list(P.e_vox), "rot_deg": list(P.rot_deg)}
    A, S, npl = P.A, P.support, P.A.n
    nP = len(npl)
    M = float(P.b.numel())
    nz_norm = n_diffs(tuple(int(v) for v in A.vol_shape))[0]

    norm2 = masked_norm_sq(A, S, n_power) * 1.10  # margin: the geometry moves a little
    L = 2.0 / M * norm2 + 8.0 * tvz / nz_norm
    x, hcg = cg_start(P, n_cg, tvz)
    hist = {"cg_data_loss": hcg["data_loss"]}
    b0 = P.b
    b_s = b0.clone()
    cum = torch.zeros(b0.shape[1], 2, device="cuda")
    outer = []
    for k in range(n_outer):
        rec = {"k": k, "depth": [], "rot": []}
        with torch.no_grad():
            rec["dl_start"] = _misfit_planes(P, x, b_s, range(nP)) / M
            if do_depth:
                for i in range(1 if fix0 else 0, nP):
                    e, _, r = _line_search(lambda e, i=i: _misfit_planes(P, x, b_s, [i], e=[e]), P.e_vox[i], d_e)
                    if e != P.e_vox[i]:
                        P.set_plane(i, e_vox=e)
                    rec["depth"].append({"plane": i, **r})
            if do_rot:
                if rot_mode == "global":
                    th, _, r = _line_search(lambda t: _misfit_planes(P, x, b_s, range(nP), rot=[t] * nP),
                                            P.rot_deg[0], d_r)
                    for i in range(nP):
                        if th != P.rot_deg[i]:
                            P.set_plane(i, rot_deg=th)
                    rec["rot"].append({"plane": "all", **r})
                else:
                    for i in range(nP):
                        th, _, r = _line_search(lambda t, i=i: _misfit_planes(P, x, b_s, [i], rot=[t]),
                                                P.rot_deg[i], d_r)
                        if th != P.rot_deg[i]:
                            P.set_plane(i, rot_deg=th)
                        rec["rot"].append({"plane": i, **r})
            rec["dl_after_geom"] = _misfit_planes(P, x, b_s, range(nP)) / M
            if model != "none":
                m = A(x)
                b_s, cum, rec["shifts"] = shift_step(m, b0, b_s, cum, npl, search, whiten, model, sigma, max_shift,
                                                     tag="georef")
                del m
        rec["e_vox"], rec["rot_deg"] = list(P.e_vox), list(P.rot_deg)
        print(f"georef outer {k}: data {rec['dl_start']:.4e} -> {rec['dl_after_geom']:.4e} after geometry; "
              f"e_vox {[round(v, 1) for v in P.e_vox]} rot {[round(v, 4) for v in P.rot_deg]}", flush=True)
        outer.append(rec)
        x = fista(A, b_s, x, n_inner, L, tvz, P.zr, S, hist, tag=f"o{k}")
        d_e *= 0.5
        d_r *= 0.5
    with torch.no_grad():
        dl_final = _misfit_planes(P, x, b_s, range(nP)) / M
        dl_final_orig = _misfit_planes(P, x, b0, range(nP)) / M
    del b_s
    info = {"tvz": tvz, "n_outer": n_outer, "n_cg": n_cg, "n_inner": n_inner, "refine_depth": do_depth,
            "fix_plane0": fix0, "refine_rot": do_rot, "rot_mode": rot_mode, "shift_model": model,
            "smooth_sigma": sigma, "max_shift_px": max_shift, "whiten": whiten, "L": L, "norm2_AS": norm2,
            "sigma2_est": P.sigma2_est, "geom_start": geom0, "e_vox": list(P.e_vox), "rot_deg": list(P.rot_deg),
            "dl_final": dl_final, "dl_final_vs_unshifted_data": dl_final_orig, "outer": outer,
            "n_per_plane": list(npl)}
    if model != "none" or P.shifts is not None:  # keep shifts from correct_from so corrections chain
        info |= {"shift_planes": _plane_summary(cum, npl), **shift_lists(P, cum)}
    return {"x": x, "info": info, "history": hist}
