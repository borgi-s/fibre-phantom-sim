"""GPU solvers with ground-truth-free stopping rules (exp11 fast-recon sweep).

All solvers minimise (or, for CG, solve the normal equations of)

    mean((A x - b)**2) + sum_d w_d * mean(diff_d(x)**2)  [+ w_h * mean(huber_xy(x))]

i.e. EXACTLY the objective of reconstruct.reconstruct (squared-L2 gradient penalty per axis,
weights (wz, wy, wx), dim 0 = fibre / beam axis), optionally with an edge-preserving
transverse (xy) isotropic Huber-TV term. A Monitor is called every iteration with the
current iterate and records, for a set of stopping rules that do NOT use the ground truth,
the iteration at which each rule first fires plus a GPU snapshot of the iterate there; the
oracle (best corr with GT) snapshot is kept too, so every rule can be scored afterwards.
"""
import math
import time

import torch


def n_diffs(shape):
    nz, ny, nx = shape
    return ((nz - 1) * ny * nx, nz * (ny - 1) * nx, nz * ny * (nx - 1))


def sqtv_grad(x, w, nd, zr=None):
    """Gradient and value of sum_d w_d * sum(diff_d(x)**2) / N_d (closed form, no autograd).

    zr = (z0, z1): the fibre-axis (dim 0) term only couples slices z0..z1-1, i.e. no penalty across the
    object's entry / exit faces (where the truth itself jumps to air) or inside the depth padding.
    """
    g = torch.zeros_like(x)
    loss = 0.0
    for ax, (wi, ni) in enumerate(zip(w, nd)):
        if not wi:
            continue
        xs, gs = (x[zr[0]:zr[1]], g[zr[0]:zr[1]]) if (ax == 0 and zr) else (x, g)
        d = torch.diff(xs, dim=ax)
        c = 2.0 * wi / ni
        loss += wi * float(torch.sum(d * d)) / ni
        hi = [slice(None)] * 3
        lo = [slice(None)] * 3
        hi[ax] = slice(1, None)
        lo[ax] = slice(None, -1)
        gs[tuple(hi)] += c * d
        gs[tuple(lo)] -= c * d
    return g, loss


def huber_xy(x, wh, eps):
    """w_h * mean(sqrt(gy^2 + gx^2 + eps^2) - eps): smoothed isotropic TV in each xy plane."""
    gy = x[:, 1:, :-1] - x[:, :-1, :-1]
    gx = x[:, :-1, 1:] - x[:, :-1, :-1]
    return wh * torch.mean(torch.sqrt(gy * gy + gx * gx + eps * eps) - eps)


def huber_grad(x, wh, eps):
    xv = x.detach().requires_grad_(True)
    val = huber_xy(xv, wh, eps)
    (g,) = torch.autograd.grad(val, xv)
    return g, float(val.detach())


def noise_var_estimate(b, n_sample=4_000_000, seed=0):
    """Per-pixel white-noise variance of the projections b (rows, n_proj, cols), no GT or I0 needed.

    Each projection is filtered with the unit-norm 3x3 second difference [[1,-2,1],[-2,4,-2],[1,-2,1]]/6,
    which passes white noise with unchanged variance and removes smooth structure; the mean of the squared
    response, winsorised at 5 robust sigmas (fibre edges, dead pixels), estimates sigma^2.
    """
    k = torch.tensor([[1., -2., 1.], [-2., 4., -2.], [1., -2., 1.]], device=b.device) / 6.0
    gen = torch.Generator(device=b.device).manual_seed(seed)
    vals = []
    per = max(1, n_sample // b.shape[1])
    for i in range(0, b.shape[1], 64):
        x = b[:, i:i + 64, :].permute(1, 0, 2).unsqueeze(1).float()
        y = torch.nn.functional.conv2d(x, k[None, None]).flatten()
        idx = torch.randint(0, y.numel(), (per * x.shape[0],), generator=gen, device=b.device)
        vals.append(y[idx])
    v = torch.cat(vals)
    s = 1.4826 * float(torch.median(v.abs()))
    v2 = torch.clamp(v * v, max=(5 * s) ** 2)
    return float(v2.mean()), s * s


def operator_norm_sq(A, n_power=15, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.rand(tuple(A.vol_shape), generator=gen, device="cuda")
    x /= torch.linalg.vector_norm(x)
    lam = 0.0
    for _ in range(n_power):
        y = A.T(A(x))
        lam = float(torch.linalg.vector_norm(y))
        x = y / lam
    return lam


class Monitor:
    """Stopping-rule bookkeeping. Rules (none uses the GT):

    disc_<tau>  discrepancy principle: data loss mean((Ax-b)^2) <= tau * sigma2, sigma2 the
                per-pixel noise variance of b (known from the counts). Only when sigma2 > 0.
    dx_<tol>    relative update ||x_k - x_{k-1}|| / ||x_k|| < tol for 3 consecutive iterations.
    obj_<tol>   relative objective change over the last 10 iterations < tol.
    Plus 'oracle' (max corr with GT, for scoring only) and 'final'.
    """

    def __init__(self, corr_fn, sigma2=0.0, taus=(0.95, 1.0, 1.05, 1.1), dx_tols=(3e-3, 1e-3, 3e-4),
                 obj_tols=(1e-3, 1e-4), min_it=3, log_every=1, sigma2_est=0.0, snap_cpu=False, keep_oracle=True,
                 snap_its=None):
        self.keep_oracle = keep_oracle
        self.snap_its = set(snap_its or ())
        self.snap_cpu = snap_cpu  # keep snapshots in host memory (big real-data volumes)
        self.corr_fn = corr_fn
        self.sigma2 = float(sigma2)
        self.sigma2_est = float(sigma2_est)
        self.rules = {}
        if self.sigma2 > 0:
            self.rules.update({f"disc_{t:g}": ("disc", t) for t in taus})
        if self.sigma2_est > 0:  # same rule with the GT-free noise estimate (usable on real data)
            self.rules.update({f"dest_{t:g}": ("dest", t) for t in taus})
        self.rules.update({f"dx_{t:g}": ("dx", t) for t in dx_tols})
        self.rules.update({f"obj_{t:g}": ("obj", t) for t in obj_tols})
        self.fired = {}  # rule -> dict(it, time, snap(GPU), corr, data_loss)
        self.snaps = {}
        self.min_it = min_it
        self.log_every = log_every
        self.hist = {"iter": [], "time": [], "data_loss": [], "obj": [], "rel_dx": [], "corr": []}
        self._dx_streak = {}
        self._objs = []
        self.best = (-2.0, -1, None)
        self.t0 = time.time()
        self.t_offset = 0.0

    def gt_free_done(self):
        need = [r for r, (k, _) in self.rules.items() if k not in ("disc", "dest")]
        return all(r in self.fired for r in need)

    def __call__(self, it, x, data_loss, obj, rel_dx):
        t = time.time() - self.t0 + self.t_offset
        corr = float(self.corr_fn(x))
        self._objs.append(obj)
        if it % self.log_every == 0:
            for k, v in (("iter", it), ("time", t), ("data_loss", data_loss), ("obj", obj),
                         ("rel_dx", rel_dx), ("corr", corr)):
                self.hist[k].append(float(v))
        if corr > self.best[0]:
            self.best = (corr, it, self._snap(x) if self.keep_oracle else None)
        if it in self.snap_its:  # fixed-iteration snapshots, scored like rules
            self.fired[f"it{it}"] = {"it": it, "time": t, "corr": corr, "data_loss": data_loss}
            self.snaps[f"it{it}"] = self._snap(x)
        if it < self.min_it:
            return
        for name, (kind, tol) in self.rules.items():
            if name in self.fired:
                continue
            hit = False
            if kind == "disc":
                hit = data_loss <= tol * self.sigma2
            elif kind == "dest":
                hit = data_loss <= tol * self.sigma2_est
            elif kind == "dx":
                s = self._dx_streak.get(name, 0) + 1 if rel_dx < tol else 0
                self._dx_streak[name] = s
                hit = s >= 3
            elif kind == "obj" and len(self._objs) > 10:
                o0, o1 = self._objs[-11], self._objs[-1]
                hit = abs(o0 - o1) / max(abs(o1), 1e-30) < tol
            if hit:
                self.fired[name] = {"it": it, "time": t, "corr": corr, "data_loss": data_loss}
                self.snaps[name] = self._snap(x)

    def finish(self, it, x):
        t = time.time() - self.t0 + self.t_offset
        self.fired["final"] = {"it": it, "time": t, "corr": float(self.corr_fn(x)), "data_loss": None}
        self.snaps["final"] = self._snap(x)
        self.fired["oracle"] = {"it": self.best[1], "time": None, "corr": self.best[0], "data_loss": None}
        if self.best[2] is not None:
            self.snaps["oracle"] = self.best[2]
        else:
            del self.fired["oracle"]

    def _snap(self, x):
        x = x.detach()
        return x.to("cpu", copy=True) if self.snap_cpu else x.clone()


def box_(x, lower, upper):
    """In-place box projection; lower / upper may be None, scalars or per-voxel tensors."""
    if torch.is_tensor(lower):
        torch.maximum(x, lower, out=x)
    elif lower is not None:
        x.clamp_(min=lower)
    if torch.is_tensor(upper):
        torch.minimum(x, upper, out=x)
    elif upper is not None:
        x.clamp_(max=upper)
    return x


def _fwd_resid(A, x, b):
    return A(x) - b


def solve_fista(A, b, mon, n_iter, w=(0.0, 0.0, 0.0), huber=None, lower=0.0, upper=None,
                restart=True, x0=None, n_power=15, stop_when_done=True, zr=None, dirpen=None, **_):
    """FISTA with box projection and (optional) O'Donoghue-Candes gradient restart."""
    shape = tuple(int(v) for v in A.vol_shape)
    nd = n_diffs(shape)
    M = float(b.numel())
    L = 2.0 / M * operator_norm_sq(A, n_power) + sum(8.0 * wi / ni for wi, ni in zip(w, nd) if wi)
    if dirpen is not None:
        L += 8.0 * dirpen.w / dirpen.N
    if huber:
        wh, eps = huber
        L += 8.0 * wh / (shape[0] * (shape[1] - 1) * (shape[2] - 1)) / eps
    x = torch.zeros(shape, device="cuda") if x0 is None else x0.clone()
    y = x.clone()
    t_k = 1.0
    it = 0
    for it in range(n_iter):
        with torch.no_grad():
            r = _fwd_resid(A, y, b)
            dl = float(torch.mean(r * r))
            g = A.T(r).mul_(2.0 / M)
            del r
            gr, rl = sqtv_grad(y, w, nd, zr)
            g.add_(gr)
            del gr
        if dirpen is not None:
            gd, dlv = dirpen.grad(y)
            g.add_(gd)
            rl += dlv
            del gd
        if huber:
            gh, hl = huber_grad(y, *huber)
            g.add_(gh)
            rl += hl
            del gh
        with torch.no_grad():
            x_new = box_(y - g / L, lower, upper)
            del g
            step = x_new - x
            rel_dx = float(torch.linalg.vector_norm(step) / torch.clamp(torch.linalg.vector_norm(x_new), min=1e-12))
            if restart and float(torch.sum((y - x_new) * step)) > 0:
                t_k = 1.0
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            y = x_new + ((t_k - 1.0) / t_new) * step
            del step
            x, t_k = x_new, t_new
        mon(it, x, dl, dl + rl, rel_dx)
        if stop_when_done and mon.gt_free_done():
            break
    mon.finish(it, x)
    return x


def solve_cg(A, b, mon, n_iter, w=(0.0, 0.0, 0.0), x0=None, stop_when_done=True, zr=None, support=None,
             dirpen=None, **_):
    """CG on the normal equations of the quadratic objective (no box constraint).

    w = 0 is CGLS (semi-convergent; the iteration count regularises). With w > 0 it converges to
    the unique minimiser of the squared-L2-regularised least squares problem. support (0/1 tensor) restricts
    the unknowns to a known region (CG on A S): exact, still linear.
    """
    shape = tuple(int(v) for v in A.vol_shape)
    nd = n_diffs(shape)
    M = float(b.numel())
    with torch.no_grad():
        S = support
        x = torch.zeros(shape, device="cuda") if x0 is None else x0.clone()
        if S is not None:
            x.mul_(S)
        s = b - A(x)  # data residual, kept up to date
        rhs_r = A.T(s).mul_(2.0 / M)
        gr, _ = sqtv_grad(x, w, nd, zr)
        if dirpen is not None:
            gr.add_(dirpen.grad(x)[0])
        r = rhs_r - gr  # = rhs - H x
        if S is not None:
            r.mul_(S)
        del rhs_r, gr
        p = r.clone()
        rs = float(torch.sum(r * r))
        it = 0
        for it in range(n_iter):
            Ap = A(p)
            Hp = A.T(Ap).mul_(2.0 / M)
            gp, _ = sqtv_grad(p, w, nd, zr)
            Hp.add_(gp)
            del gp
            if dirpen is not None:
                Hp.add_(dirpen.grad(p)[0])
            if S is not None:
                Hp.mul_(S)
            alpha = rs / float(torch.sum(p * Hp))
            x.add_(p, alpha=alpha)
            s.sub_(Ap, alpha=alpha)
            r.sub_(Hp, alpha=alpha)
            del Ap, Hp
            rs_new = float(torch.sum(r * r))
            rel_dx = abs(alpha) * float(torch.linalg.vector_norm(p)) / max(float(torch.linalg.vector_norm(x)), 1e-12)
            p.mul_(rs_new / rs).add_(r)
            rs = rs_new
            dl = float(torch.mean(s * s))
            _, rl = sqtv_grad(x, w, nd, zr)
            if dirpen is not None and it % 5 == 0:
                rl_dir = dirpen.grad(x)[1]
            rl = rl + (rl_dir if dirpen is not None else 0.0)
            mon(it, x, dl, dl + rl, rel_dx)
            if stop_when_done and mon.gt_free_done():
                break
    mon.finish(it, x)
    return x


def solve_adam(A, b, mon, n_iter, w=(0.0, 0.0, 0.0), huber=None, lower=0.0, upper=None, lr=5e-2, patience=10, cooldown=0,
               x0=None, stop_when_done=False, zr=None, **_):
    """reconstruct.reconstruct (Adam + ReduceLROnPlateau + clamp), same objective, with the Monitor."""
    shape = tuple(int(v) for v in A.vol_shape)
    nd = n_diffs(shape)
    M = float(b.numel())
    x = (torch.zeros(shape, device="cuda") if x0 is None else x0.clone()).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=patience, threshold=1e-6,
                                                       cooldown=cooldown)
    prev = x.detach().clone()
    it = 0
    for it in range(n_iter):
        with torch.no_grad():
            r = _fwd_resid(A, x.detach(), b)
            dl = float(torch.mean(r * r))
            g = A.T(r).mul_(2.0 / M)
            del r
            gr, rl = sqtv_grad(x.detach(), w, nd, zr)
            g.add_(gr)
            del gr
        if huber:
            gh, hl = huber_grad(x.detach(), *huber)
            g.add_(gh)
            rl += hl
        x.grad = g
        opt.step()
        sched.step(dl + rl)
        with torch.no_grad():
            box_(x, lower, upper)
            rel_dx = float(torch.linalg.vector_norm(x - prev) / torch.clamp(torch.linalg.vector_norm(x), min=1e-12))
            prev.copy_(x)
        mon(it, x.detach(), dl, dl + rl, rel_dx)
        if stop_when_done and mon.gt_free_done():
            break
    mon.finish(it, x.detach())
    return x.detach()


SOLVERS = {"fista": solve_fista, "cg": solve_cg, "adam": solve_adam}


# ---- orientation-aware fibre-axis penalty ------------------------------------------------------

def gauss1d(x, sigma, axis):
    """Separable Gaussian along one axis of a (Z, Y, X) tensor (replicate padding)."""
    if sigma <= 0:
        return x
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    xp = x.movedim(axis, -1)
    sh = xp.shape
    y = torch.nn.functional.conv1d(torch.nn.functional.pad(xp.reshape(-1, 1, sh[-1]), (r, r), mode="replicate"), k)
    return y.reshape(sh).movedim(-1, axis)


def fibre_slopes(vol, sig_grad=1.0, sig_xy=1.5, sig_z=8.0, max_slope=0.2, coh_ref=0.2, chunk=131_072):
    """Local fibre direction from the 3D structure tensor, as lateral shifts per z step (sy, sx).

    Gradients at scale sig_grad, tensor integrated anisotropically (sig_z along the fibre axis, sig_xy
    across, so neighbouring fibres are not averaged together); the direction is the eigenvector of the
    smallest eigenvalue. Slopes are clipped to +/- max_slope (11 deg at 0.2).
    """
    v = vol.float()
    for ax in range(3):
        v = gauss1d(v, sig_grad, ax)
    gz, gy, gx = torch.gradient(v)
    del v
    comps = {}
    for name, (a, b) in {"zz": (gz, gz), "zy": (gz, gy), "zx": (gz, gx), "yy": (gy, gy), "yx": (gy, gx),
                         "xx": (gx, gx)}.items():
        t = a * b
        t = gauss1d(t, sig_z, 0)
        t = gauss1d(t, sig_xy, 1)
        comps[name] = gauss1d(t, sig_xy, 2)
    del gz, gy, gx
    shape = vol.shape
    sy = torch.empty(shape, device=vol.device)
    sx = torch.empty(shape, device=vol.device)
    flat = {k: c.reshape(-1) for k, c in comps.items()}
    fy, fx = sy.view(-1), sx.view(-1)
    n = fy.numel()
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        T = torch.stack([torch.stack([flat["zz"][i:j], flat["zy"][i:j], flat["zx"][i:j]], -1),
                         torch.stack([flat["zy"][i:j], flat["yy"][i:j], flat["yx"][i:j]], -1),
                         torch.stack([flat["zx"][i:j], flat["yx"][i:j], flat["xx"][i:j]], -1)], -2)
        lam, ev = torch.linalg.eigh(T.double())
        d = ev[..., 0].float()  # smallest eigenvalue -> along the fibre
        # linear-structure coherence (l2 - l1) / (l2 + l1): ~0 where the tensor is isotropic (no fibre edge
        # nearby, or noise), there the direction is meaningless and the slope is shrunk to 0 (plain z penalty)
        coh = ((lam[:, 1] - lam[:, 0]) / (lam[:, 1] + lam[:, 0] + 1e-30)).float()
        wgt = (coh / coh_ref).clamp(0, 1)
        dz = torch.where(d[:, 0].abs() < 1e-6, torch.full_like(d[:, 0], 1e-6), d[:, 0])
        fy[i:j] = (d[:, 1] / dz).clamp(-max_slope, max_slope) * wgt
        fx[i:j] = (d[:, 2] / dz).clamp(-max_slope, max_slope) * wgt
    return sy, sx


class DirPenalty:
    """w * sum((x(z+1, y+sy, x+sx) - x(z, y, x))**2) / N over slices z0..z1-2 (trilinear warp).

    Replaces the plain dim-0 difference: it smooths ALONG the local fibre direction. Quadratic in x, so
    grad(p) = 2 w / N D^T D p is exact for CG (adjoint via autograd of grid_sample).
    """

    def __init__(self, shape, sy, sx, w, zr=None, n_norm=None):
        nz, ny, nx = shape
        self.z0, self.z1 = zr if zr else (0, nz)
        self.w = float(w)
        self.N = float(n_norm or (nz - 1) * ny * nx)
        dev = sy.device
        z = torch.arange(self.z0, self.z1 - 1, device=dev, dtype=torch.float32)
        y = torch.arange(ny, device=dev, dtype=torch.float32)
        x = torch.arange(nx, device=dev, dtype=torch.float32)
        Z, Y, X = torch.meshgrid(z, y, x, indexing="ij")
        zs = slice(self.z0, self.z1 - 1)
        Zt, Yt, Xt = Z + 1.0, Y + sy[zs], X + sx[zs]
        self.grid = torch.stack([2 * Xt / (nx - 1) - 1, 2 * Yt / (ny - 1) - 1, 2 * Zt / (nz - 1) - 1], -1)[None]
        del Z, Y, X, Zt, Yt, Xt

    def diff(self, x):
        warped = torch.nn.functional.grid_sample(x[None, None], self.grid, mode="bilinear", padding_mode="border",
                                                 align_corners=True)[0, 0]
        return warped - x[self.z0:self.z1 - 1]

    def grad(self, x):
        xv = x.detach().requires_grad_(True)
        with torch.enable_grad():
            d = self.diff(xv)
            val = self.w * torch.sum(d * d) / self.N
            (g,) = torch.autograd.grad(val, xv)
        return g, float(val.detach())
