"""Shared memory-lean FISTA + closed-form, z-chunked regulariser gradients for zoo methods m04/m05/m06/m10.

Objective (same units as fastrecon / reconstruct.reconstruct):

    mean(W * (A x - b)**2)  +  sum_k  R_k(x),     x >= 0,  x = 0 outside P.support

W = 1 (plain LS) or a per-pixel statistical weight (m10). Every regulariser is w * sum(phi(diffs)) / N with N the
SAME normaliser fastrecon uses for that difference set ((nz-1)*ny*nx for z, nz*(ny-1)*(nx-1) for the xy / 3D
isotropic terms), so weights are directly comparable with the earlier squared-z weights (5e3 paper .. 5e6).
All z-differences only couple slices z0..z1-1 (P.zr): no penalty across the sample entry / exit faces.

phi for the edge-preserving terms is the smoothed TV ("Charbonnier" / pseudo-Huber) sqrt(d^2 + eps^2) - eps:
quadratic (curvature 1/eps) for |d| << eps, |d| - eps (L1) for |d| >> eps.

Solver: projected FISTA with O'Donoghue-Candes gradient restart and backtracking on L (Scheinberg-Goldfarb-Bai
variant: L may shrink by 0.9 per iteration and doubles on a failed sufficient-decrease test, capped at the global
bound L_data + sum(reg Lipschitz), where every step is accepted). The global bound of a smoothed TV term is
w*||D||^2/(eps*N) which, for small eps, is far above the curvature actually seen along the iterates; with a fixed
1/L_global step the data term would barely move in 150 iterations. A x is tracked linearly (A y = A x_new +
beta (A x_new - A x)), so one iteration still costs one forward + one back projection (+1 forward per rejection).

Memory: four persistent volumes (x, y, g, x_new) + the transient per-plane A.T output + a few sinograms;
regulariser terms are computed in z-slabs of SLAB slices (closed form, no autograd).
"""
import math
import time

import torch

from phantom_sim.fastrecon import Monitor, solve_cg

SLAB = 32


def _s64(t):
    return float(torch.sum(t, dtype=torch.float64))


# ---------------------------------------------------------------------------------------------------------------
# regularisers: each  f(x, g) -> value ; adds its gradient into g in place (g None: value only)
# ---------------------------------------------------------------------------------------------------------------

def _zpairs(nz, zr):
    """Range of base slices z with a valid z difference x[z+1]-x[z]: z0 <= z < z1-1."""
    z0, z1 = (0, nz) if zr is None else (max(0, int(zr[0])), min(nz, int(zr[1])))
    return z0, max(z0, z1 - 1)


def sq_z(w, zr):
    """w * sum((x[z+1]-x[z])^2) / ((nz-1) ny nx), z pairs inside zr (== fastrecon.sqtv_grad dim-0 term)."""
    def f(x, g):
        nz, ny, nx = x.shape
        N = (nz - 1) * ny * nx
        c = 2.0 * w / N
        za0, zb0 = _zpairs(nz, zr)
        val = 0.0
        for za in range(za0, zb0, SLAB):
            zb = min(zb0, za + SLAB)
            d = x[za + 1:zb + 1] - x[za:zb]
            val += _s64(d * d)
            if g is None:
                continue
            g[za + 1:zb + 1].add_(d, alpha=c)
            g[za:zb].sub_(d, alpha=c)
        return w * val / N
    f.lip = lambda shape: 8.0 * w / ((shape[0] - 1) * shape[1] * shape[2])
    return f


def charb_z(w, eps, zr):
    """w * sum(sqrt(dz^2+eps^2)-eps) / ((nz-1) ny nx): smoothed L1-TV along z only (fibre axis)."""
    def f(x, g):
        nz, ny, nx = x.shape
        N = (nz - 1) * ny * nx
        c = w / N
        za0, zb0 = _zpairs(nz, zr)
        val = 0.0
        for za in range(za0, zb0, SLAB):
            zb = min(zb0, za + SLAB)
            d = x[za + 1:zb + 1] - x[za:zb]
            s = torch.sqrt(d * d + eps * eps)
            val += _s64(s) - eps * d.numel()
            if g is None:
                continue
            d.div_(s)
            del s
            g[za + 1:zb + 1].add_(d, alpha=c)
            g[za:zb].sub_(d, alpha=c)
        return w * val / N
    f.lip = lambda shape: 4.0 * w / ((shape[0] - 1) * shape[1] * shape[2]) / eps
    return f


def charb_xy(w, eps):
    """w * sum(sqrt(gy^2+gx^2+eps^2)-eps) / (nz (ny-1)(nx-1)): == fastrecon.huber_xy, closed-form chunked grad."""
    def f(x, g):
        nz, ny, nx = x.shape
        N = nz * (ny - 1) * (nx - 1)
        c = w / N
        val = 0.0
        for za in range(0, nz, SLAB):
            zb = min(nz, za + SLAB)
            xs = x[za:zb]
            base = xs[:, :-1, :-1]
            gy = xs[:, 1:, :-1] - base
            gx = xs[:, :-1, 1:] - base
            s = torch.sqrt(gy * gy + gx * gx + eps * eps)
            val += _s64(s) - eps * s.numel()
            if g is None:
                continue
            gy.div_(s)
            gx.div_(s)
            del s
            gs = g[za:zb]
            gs[:, 1:, :-1].add_(gy, alpha=c)
            gs[:, :-1, 1:].add_(gx, alpha=c)
            gs[:, :-1, :-1].sub_(gy.add_(gx), alpha=c)
            del gy, gx
        return w * val / N
    f.lip = lambda shape: 8.0 * w / (shape[0] * (shape[1] - 1) * (shape[2] - 1)) / eps
    return f


def charb_3d(w, eps, zr):
    """w * sum(sqrt(gz^2+gy^2+gx^2+eps^2)-eps) / (nz (ny-1)(nx-1)): isotropic 3D smoothed TV.

    Forward differences on voxels (z, y<ny-1, x<nx-1); gz = x[z+1]-x[z] only for z0 <= z < z1-1 (P.zr), 0 elsewhere
    (so outside zr and across the faces the term degenerates to the xy Huber-TV).
    """
    def f(x, g):
        nz, ny, nx = x.shape
        N = nz * (ny - 1) * (nx - 1)
        c = w / N
        pz0, pz1 = _zpairs(nz, zr)
        val = 0.0
        for za in range(0, nz, SLAB):
            zb = min(nz, za + SLAB)
            xs = x[za:zb]
            base = xs[:, :-1, :-1]
            gy = xs[:, 1:, :-1] - base
            gx = xs[:, :-1, 1:] - base
            q = gy * gy + gx * gx
            va, vb = max(za, pz0), min(zb, pz1)  # base slices of this slab with a valid z difference
            gz = None
            if vb > va:
                gz = x[va + 1:vb + 1, :-1, :-1] - x[va:vb, :-1, :-1]
                q[va - za:vb - za].addcmul_(gz, gz)
            q.add_(eps * eps).sqrt_()  # q = s
            val += _s64(q) - eps * q.numel()
            if g is None:
                continue
            gy.div_(q)
            gx.div_(q)
            gs = g[za:zb]
            gs[:, 1:, :-1].add_(gy, alpha=c)
            gs[:, :-1, 1:].add_(gx, alpha=c)
            gs[:, :-1, :-1].sub_(gy.add_(gx), alpha=c)
            del gy, gx
            if gz is not None:
                gz.div_(q[va - za:vb - za])
                g[va + 1:vb + 1, :-1, :-1].add_(gz, alpha=c)
                g[va:vb, :-1, :-1].sub_(gz, alpha=c)
                del gz
            del q
        return w * val / N
    f.lip = lambda shape: 12.0 * w / (shape[0] * (shape[1] - 1) * (shape[2] - 1)) / eps
    return f


# ---------------------------------------------------------------------------------------------------------------
# operator norm, warm start, FISTA
# ---------------------------------------------------------------------------------------------------------------

def op_norm_sq(A, W=None, n_power=10, seed=0):
    """Largest eigenvalue of A^T W A (power iteration; W None -> A^T A)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.rand(tuple(A.vol_shape), generator=gen, device="cuda")
    x /= torch.linalg.vector_norm(x)
    lam = 0.0
    for _ in range(n_power):
        with torch.no_grad():
            r = A(x)
            if W is not None:
                r.mul_(W)
            y = A.T(r)
            del r
            lam = float(torch.linalg.vector_norm(y))
            x = y.div_(lam)
            del y
    del x
    torch.cuda.empty_cache()
    return lam


def project_(x, support):
    """x <- max(x, 0) * support (in place)."""
    return x.clamp_(min=0.0).mul_(support)


def cg_warm_start(P, n_iter, wz=5e3):
    """n_iter CG iterations on mean((Ax-b)^2) + wz*mean(dz^2) (z only inside zr) with the support, then x>=0."""
    mon = Monitor(lambda x: 0.0, dx_tols=(), obj_tols=(), keep_oracle=False, snap_cpu=True)
    x = solve_cg(P.A, P.b, mon, n_iter=n_iter, w=(wz, 0.0, 0.0), stop_when_done=False, zr=P.zr,
                 support=P.support)
    mon.snaps.clear()
    del mon
    torch.cuda.empty_cache()
    return project_(x, P.support)


def _data(Ax, b, W, M):
    r = Ax - b
    v = _s64(W * r * r) if W is not None else _s64(r * r)
    del r
    return v / M


def fista(P, regs, n_iter, W=None, x0=None, obj_tol=1e-4, min_it=20, n_power=10, lip_safety=1.05,
          restart=True, backtrack=True, shrink=0.9, refresh=50, log_every=10, tag="fista"):
    """Projected FISTA (x>=0, support), gradient restart, optional backtracking on L (see module doc).

    Early stop (allowed by the zoo spec): relative objective change over the last 10 iterations < obj_tol
    (fastrecon.Monitor 'obj' plateau rule), only after min_it iterations. obj_tol <= 0 disables it.
    Returns x, info, history. W (sinogram-shaped) -> weighted data term mean(W (Ax-b)^2).
    """
    A, b, S = P.A, P.b, P.support
    shape = tuple(int(v) for v in A.vol_shape)
    M = float(b.numel())
    t0 = time.time()
    lam = op_norm_sq(A, W, n_power)
    L_data = 2.0 / M * lam * lip_safety
    L_reg = sum(r.lip(shape) for r in regs)
    L_max = L_data + L_reg
    L = L_data if backtrack else L_max
    t_norm = time.time() - t0
    print(f"[{tag}] L_data {L_data:.4g}  L_reg(global) {L_reg:.4g}  backtrack {backtrack}  "
          f"(power it {t_norm:.0f} s)", flush=True)

    with torch.no_grad():
        x = torch.zeros(shape, device="cuda") if x0 is None else x0
        project_(x, S)
        Ax = A(x)
        y = x.clone()
        Ay = Ax.clone()
        xn = torch.empty_like(x)
    t_k = 1.0
    hist = {"iter": [], "time": [], "data_loss": [], "reg": [], "obj": [], "rel_dx": [], "L": [], "n_bt": []}
    objs = []
    stop = "n_iter"
    it = -1
    n_rej = 0
    t1 = time.time()
    for it in range(n_iter):
        with torch.no_grad():
            if refresh and it > 0 and it % refresh == 0:  # kill float drift of the linear A y tracking
                del Ay
                Ay = A(y)
            r = Ay - b
            dl_y = (_s64(W * r * r) if W is not None else _s64(r * r)) / M
            if W is not None:
                r.mul_(W)
            g = A.T(r)
            del r
            g.mul_(2.0 / M)
            rl_y = 0.0
            for reg in regs:
                rl_y += reg(y, g)
            F_y = dl_y + rl_y
            L_prev = L
            L_try = max(L * shrink, 1e-30) if backtrack else L_max
            n_bt = 0
            while True:
                torch.add(y, g, alpha=-1.0 / L_try, out=xn)
                project_(xn, S)
                Axn = A(xn)
                dl_n = _data(Axn, b, W, M)
                rl_n = sum(reg(xn, None) for reg in regs)
                F_n = dl_n + rl_n
                if L_try >= L_max:
                    break
                ip = 0.0
                nsq = 0.0
                for za in range(0, shape[0], 64):
                    zb = min(shape[0], za + 64)
                    d = xn[za:zb] - y[za:zb]
                    ip += _s64(g[za:zb] * d)
                    nsq += _s64(d * d)
                    del d
                Q = F_y + ip + 0.5 * L_try * nsq
                if F_n <= Q + 1e-9 * abs(F_y):
                    break
                n_bt += 1
                n_rej += 1
                del Axn
                L_try = min(2.0 * L_try, L_max)
            L = L_try
            del g
            dot = 0.0
            ns = 0.0
            nn = 0.0
            for za in range(0, shape[0], 64):
                zb = min(shape[0], za + 64)
                st = xn[za:zb] - x[za:zb]
                dot += _s64((y[za:zb] - xn[za:zb]) * st)
                ns += _s64(st * st)
                nn += _s64(xn[za:zb] * xn[za:zb])
                del st
            rel_dx = math.sqrt(ns) / max(math.sqrt(nn), 1e-30)
            if restart and dot > 0:
                t_k = 1.0
            theta = L_prev / L if backtrack else 1.0
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * theta * t_k * t_k))
            beta = (t_k - 1.0) / t_new
            # y_new = xn + beta (xn - x) built in the old x buffer; same for A y
            x.sub_(xn).mul_(-beta).add_(xn)
            Ax.sub_(Axn).mul_(-beta).add_(Axn)
            x, y, xn = xn, x, y
            Ax, Ay = Axn, Ax
            del Axn
            t_k = t_new
        obj = F_n
        objs.append(obj)
        if it % log_every == 0 or it == n_iter - 1:
            for k, v in (("iter", it), ("time", time.time() - t1), ("data_loss", dl_n), ("reg", rl_n), ("obj", obj),
                         ("rel_dx", rel_dx), ("L", L), ("n_bt", n_bt)):
                hist[k].append(float(v))
            print(f"[{tag}] it {it:4d}  t {time.time() - t1:6.0f} s  data {dl_n:.6g}  reg {rl_n:.4g}  "
                  f"obj {obj:.7g}  dx {rel_dx:.2e}  L {L:.3g}  bt {n_bt}", flush=True)
        if obj_tol > 0 and it >= min_it and len(objs) > 10:
            o0, o1 = objs[-11], objs[-1]
            if abs(o0 - o1) / max(abs(o1), 1e-30) < obj_tol:
                stop = f"obj_plateau_{obj_tol:g}"
                break
    if not hist["iter"] or hist["iter"][-1] != it:
        for k, v in (("iter", it), ("time", time.time() - t1), ("data_loss", dl_n), ("reg", rl_n), ("obj", obj),
                     ("rel_dx", rel_dx), ("L", L), ("n_bt", n_bt)):
            hist[k].append(float(v))
    del y, xn, Ax, Ay
    torch.cuda.empty_cache()
    info = {"L_data": L_data, "L_reg_global": L_reg, "L_final": L, "lam_ATWA": lam, "n_iter_run": it + 1,
            "n_rejected_steps": n_rej, "stop": stop, "backtrack": backtrack,
            "t_norm_s": t_norm, "t_fista_s": time.time() - t1, "final_data_loss": dl_n, "final_reg": rl_n,
            "final_obj": obj, "data_over_sigma2_est": dl_n / P.sigma2_est if P.sigma2_est else None,
            "sigma2_est": P.sigma2_est, "zr": list(P.zr)}
    return x, info, hist


def run_generic(P, params, smoke, regs, tag, W=None, extra_info=None):
    """CG warm start (n_warm, default 15; 0 = start from zeros) + projected FISTA; smoke = 1 + 2 iterations."""
    n_warm = 1 if smoke else int(params.get("n_warm", 15))
    n_iter = 2 if smoke else int(params.get("n_iter", 150))
    t0 = time.time()
    x0 = cg_warm_start(P, n_warm, float(params.get("warm_wz", 5e3))) if n_warm > 0 else None
    t_warm = time.time() - t0
    x, info, hist = fista(P, regs, n_iter, W=W, x0=x0, obj_tol=float(params.get("obj_tol", 1e-4)),
                          min_it=int(params.get("min_it", 20)), n_power=1 if smoke else int(params.get("n_power", 10)),
                          lip_safety=2.0 if smoke else 1.05, backtrack=bool(params.get("backtrack", True)),
                          log_every=1 if smoke else 5, tag=tag)
    info.update({"n_warm_cg": n_warm, "warm_wz": float(params.get("warm_wz", 5e3)), "t_warm_s": t_warm,
                 "n_iter_max": n_iter})
    if extra_info:
        info.update(extra_info)
    return {"x": x, "info": info, "history": hist}
