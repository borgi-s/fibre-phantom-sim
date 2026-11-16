"""Method 7: reconstruction with per-projection sub-pixel position refinement (alternating scheme).

The paper recon (notebook cells 79-86) learned per-projection detector shifts jointly with the volume and gave
the crispest fibres. Here the shifts are found by alternation, which is simpler and more robust than joint Adam:

  x0 = CG on the support (n_cg iterations, squared tvz restricted to zr)
  repeat n_outer times:
      m = A x;  for every projection j estimate the residual 2D shift of the (already shifted) measured image
      b_s[:, j, :] relative to m[:, j, :] by windowed, partially whitened cross-correlation + 3-point parabolic
      sub-pixel peak fit; accumulate, remove the global mean shift, optionally smooth across the 21x21 grid,
      cap the length to max_shift_px; resample the ORIGINAL data once with the cumulative shift (Fourier shift
      with replicate padding) -> b_s
      x = FISTA(b_s), n_inner iterations warm-started, x >= 0, x = 0 outside P.support, squared tvz within zr

Objective of the inner solver: mean((A x - b_s)^2) + tvz * sum_{zr}(diff_z x)^2 / N_z  (fastrecon convention).
Shifts are in detector pixels (55 um); dy along detector rows (dim 0 of b), dx along columns (dim 2).

params: tvz (5e3), n_outer (4), max_shift_px (2.0), n_cg (15), n_inner (25), smooth_sigma (0.0, grid units),
        shift_model ('free'; 'poly0' / 'poly1' / 'poly2' = per-plane polynomial over the source grid, applied to
        each increment before smoothing), whiten (0.5, cross-power whitening exponent), n_power (10)
"""
import math

import numpy as np
import torch

from phantom_sim.fastrecon import Monitor, n_diffs, solve_cg

GRID = 21


# ---- shared helpers (also used by multibang) -----------------------------------------------------

def masked_norm_sq(A, S, n_power, seed=0):
    """||A S||^2 by power iteration (S a 0/1 volume)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.rand(tuple(A.vol_shape), generator=gen, device="cuda").mul_(S)
    x /= torch.linalg.vector_norm(x)
    lam = 0.0
    for _ in range(n_power):
        y = A.T(A(x)).mul_(S)
        lam = float(torch.linalg.vector_norm(y))
        x = y.div_(lam)
    del x
    return lam


def add_tvz_grad_(g, x, w, nz_norm, zr):
    """g += grad of w * sum_{z0<=z<z1-1}(x[z+1]-x[z])^2 / nz_norm; returns the term value."""
    if not w:
        return 0.0
    z0, z1 = zr
    d = torch.diff(x[z0:z1], dim=0)
    c = 2.0 * w / nz_norm
    g[z0 + 1:z1].add_(d, alpha=c)
    g[z0:z1 - 1].sub_(d, alpha=c)
    val = w * float(torch.sum(d * d)) / nz_norm
    del d
    return val


def fista(A, b, x0, n_iter, L, tvz, zr, S, hist, extra=None, tag="", prox=None):
    """Projected FISTA (x >= 0, x = 0 outside S) with gradient restart. extra(y, g) adds a gradient in place and
    returns the term value; prox(z, t) maps z in place to an (approximate) prox of step t and returns the
    term value at the result. Memory: x, y, g, step (4 volumes) + one sinogram."""
    shape = tuple(int(v) for v in A.vol_shape)
    nz_norm = n_diffs(shape)[0]
    M = float(b.numel())
    x = x0  # never modified in place
    y = x.clone()
    t_k = 1.0
    for it in range(n_iter):
        with torch.no_grad():
            r = A(y).sub_(b)
            dl = float(torch.mean(r * r))
            g = A.T(r).mul_(2.0 / M)
            del r
            rl = add_tvz_grad_(g, y, tvz, nz_norm, zr)
            if extra is not None:
                rl += extra(y, g)
            g.mul_(-1.0 / L).add_(y)
            if prox is not None:
                rl += prox(g, 1.0 / L)
            g.clamp_(min=0.0).mul_(S)  # g is now x_new
            step = g - x
            rel_dx = float(torch.linalg.vector_norm(step) / torch.clamp(torch.linalg.vector_norm(g), min=1e-12))
            if float(torch.sum((y - g) * step)) > 0:
                t_k = 1.0
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            y.copy_(g).add_(step, alpha=(t_k - 1.0) / t_new)
            del step
            x, t_k = g, t_new
        hist.setdefault("stage", []).append(tag)
        hist.setdefault("data_loss", []).append(dl)
        hist.setdefault("obj", []).append(dl + rl)
        hist.setdefault("rel_dx", []).append(rel_dx)
    del y
    return x


def cg_start(P, n_cg, tvz):
    mon = Monitor(lambda x: 0.0, dx_tols=(), obj_tols=(), keep_oracle=False, snap_cpu=True)
    x = solve_cg(P.A, P.b, mon, n_iter=n_cg, w=(float(tvz), 0.0, 0.0), stop_when_done=False, zr=P.zr,
                 support=P.support)
    mon.snaps.clear()
    x.clamp_(min=0.0).mul_(P.support)
    return x, mon.hist


# ---- shift estimation / resampling ---------------------------------------------------------------

def _tukey(n, alpha=0.5, device="cuda"):
    w = np.ones(n)
    k = int(alpha * (n - 1) / 2)
    if k > 0:
        t = np.arange(k) / (alpha * (n - 1) / 2)
        w[:k] = 0.5 * (1 - np.cos(np.pi * t))
        w[-k:] = w[:k][::-1]
    return torch.tensor(w, dtype=torch.float32, device=device)


def estimate_shifts(m, d, search, whiten=0.5, chunk=96):
    """Shift s (rows, cols) of each image d[:, j, :] relative to m[:, j, :] (d(r) ~ m(r - s)), in pixels."""
    H, n, W = m.shape
    win = _tukey(H)[:, None] * _tukey(W)[None, :]
    R = int(search)
    out = torch.zeros(n, 2, device="cuda")
    peak_q = torch.zeros(n, device="cuda")
    for j0 in range(0, n, chunk):
        j1 = min(n, j0 + chunk)
        mm = m[:, j0:j1, :].permute(1, 0, 2)
        dd = d[:, j0:j1, :].permute(1, 0, 2)
        mm = (mm - mm.mean(dim=(1, 2), keepdim=True)) * win
        dd = (dd - dd.mean(dim=(1, 2), keepdim=True)) * win
        X = torch.fft.rfft2(dd) * torch.conj(torch.fft.rfft2(mm))
        if whiten:
            X = X / torch.clamp(X.abs(), min=1e-20) ** whiten
        cc = torch.fft.irfft2(X, s=(H, W))
        cc = torch.roll(cc, shifts=(R + 1, R + 1), dims=(1, 2))[:, :2 * R + 3, :2 * R + 3]  # lags -R-1..R+1
        c = cc.shape[0]
        inner = cc[:, 1:-1, 1:-1].reshape(c, -1)
        k = torch.argmax(inner, dim=1)
        iy = k // (2 * R + 1) + 1
        ix = k % (2 * R + 1) + 1
        ar = torch.arange(c, device="cuda")
        c0 = cc[ar, iy, ix]
        ym, yp = cc[ar, iy - 1, ix], cc[ar, iy + 1, ix]
        xm, xp = cc[ar, iy, ix - 1], cc[ar, iy, ix + 1]
        dy = 0.5 * (ym - yp) / torch.clamp(ym - 2 * c0 + yp, max=-1e-30)
        dx = 0.5 * (xm - xp) / torch.clamp(xm - 2 * c0 + xp, max=-1e-30)
        out[j0:j1, 0] = (iy - 1 - R).float() + dy.clamp(-0.5, 0.5)
        out[j0:j1, 1] = (ix - 1 - R).float() + dx.clamp(-0.5, 0.5)
        peak_q[j0:j1] = c0 / torch.clamp(cc.reshape(c, -1).std(dim=1), min=1e-30)
    return out, peak_q


def shift_images(b, s, pad=8, chunk=96):
    """out[:, j, :] = b[:, j, :] shifted by s[j] (rows, cols): out(r) = b(r - s). Fourier shift, replicate pad."""
    H, n, W = b.shape
    out = torch.empty_like(b)
    ky = torch.fft.fftfreq(H + 2 * pad, device="cuda")[:, None]
    kx = torch.fft.rfftfreq(W + 2 * pad, device="cuda")[None, :]
    for j0 in range(0, n, chunk):
        j1 = min(n, j0 + chunk)
        im = b[:, j0:j1, :].permute(1, 0, 2).unsqueeze(1)
        im = torch.nn.functional.pad(im, (pad, pad, pad, pad), mode="replicate")[:, 0]
        F = torch.fft.rfft2(im)
        sy = s[j0:j1, 0][:, None, None]
        sx = s[j0:j1, 1][:, None, None]
        F = F * torch.exp(-2j * math.pi * (ky[None] * sy + kx[None] * sx))
        res = torch.fft.irfft2(F, s=(H + 2 * pad, W + 2 * pad))[:, pad:pad + H, pad:pad + W]
        out[:, j0:j1, :] = res.permute(1, 0, 2)
    return out


def _smooth_grid(s, n_per_plane, sigma):
    """Gaussian smoothing of each plane's (21 x 21) shift map (acquisition order assumed row-major)."""
    if not sigma:
        return s
    from scipy.ndimage import gaussian_filter
    a = s.cpu().numpy()
    i = 0
    for n in n_per_plane:
        if n == GRID * GRID:
            for c in range(2):
                a[i:i + n, c] = gaussian_filter(a[i:i + n, c].reshape(GRID, GRID), sigma, mode="nearest").ravel()
        i += n
    return torch.tensor(a, device=s.device)


def _poly_grid(s, n_per_plane, order):
    """Least-squares fit of each plane's shift map by a polynomial of the given total order in the (21 x 21) grid
    coordinates (order 0 = one rigid offset per plane, 1 = + linear ramps (depth / grid-scale errors), 2 = + quadratic).
    Planes that are not a full 21 x 21 grid get a constant."""
    out = torch.empty_like(s)
    i = 0
    for n in n_per_plane:
        if n == GRID * GRID:
            g = (torch.arange(GRID, device=s.device, dtype=torch.float32) - (GRID - 1) / 2) / ((GRID - 1) / 2)
            u = g.repeat_interleave(GRID)  # row index of the projection on the grid (row-major order)
            v = g.repeat(GRID)
            cols = [u ** p * v ** q for p in range(order + 1) for q in range(order + 1 - p)]
        else:
            cols = [torch.ones(n, device=s.device)]
        X = torch.stack(cols, 1)
        coef = torch.linalg.lstsq(X, s[i:i + n]).solution
        out[i:i + n] = X @ coef
        i += n
    return out


def shift_model(res, n_per_plane, model, sigma):
    """Constrain a raw per-projection shift estimate: model 'free' (as estimated), 'poly0' / 'poly1' / 'poly2'
    (per-plane polynomial over the source grid); then optional Gaussian smoothing over the grid (sigma)."""
    if model.startswith("poly"):
        res = _poly_grid(res, n_per_plane, int(model[4:]))
    elif model != "free":
        raise ValueError(f"unknown shift_model {model}")
    return _smooth_grid(res, n_per_plane, sigma)


def _cap(s, max_shift):
    ln = torch.linalg.vector_norm(s, dim=1, keepdim=True)
    f = torch.clamp(max_shift / torch.clamp(ln, min=1e-12), max=1.0)
    return s * f, float((ln[:, 0] >= max_shift * 0.999).float().mean())


def _plane_summary(s, n_per_plane):
    out, i = [], 0
    for n in n_per_plane:
        a = s[i:i + n]
        ln = torch.linalg.vector_norm(a, dim=1)
        out.append({"mean_dy": float(a[:, 0].mean()), "mean_dx": float(a[:, 1].mean()),
                    "rms_dy": float(a[:, 0].pow(2).mean().sqrt()), "rms_dx": float(a[:, 1].pow(2).mean().sqrt()),
                    "mean_abs": float(ln.mean()), "max_abs": float(ln.max())})
        i += n
    return out


def run(P, params, smoke):
    tvz = float(params.get("tvz", 5e3))
    n_outer = 1 if smoke else int(params.get("n_outer", 4))
    max_shift = float(params.get("max_shift_px", 2.0))
    n_cg = 2 if smoke else int(params.get("n_cg", 15))
    n_inner = 2 if smoke else int(params.get("n_inner", 25))
    sigma = float(params.get("smooth_sigma", 0.0))
    model = str(params.get("shift_model", "free"))
    whiten = float(params.get("whiten", 0.5))
    n_power = 2 if smoke else int(params.get("n_power", 10))
    search = int(math.ceil(max_shift)) + 2
    A, S, npl = P.A, P.support, P.A.n
    M = float(P.b.numel())
    nz_norm = n_diffs(tuple(int(v) for v in A.vol_shape))[0]

    norm2 = masked_norm_sq(A, S, n_power) * 1.05
    L = 2.0 / M * norm2 + 8.0 * tvz / nz_norm
    x, hcg = cg_start(P, n_cg, tvz)
    hist = {"cg_data_loss": hcg["data_loss"]}
    b0 = P.b
    b_s = b0.clone()
    cum = torch.zeros(b0.shape[1], 2, device="cuda")
    outer = []
    for k in range(n_outer):
        with torch.no_grad():
            m = A(x)
            b_s, cum, rec = shift_step(m, b0, b_s, cum, npl, search, whiten, model, sigma, max_shift)
            del m
        outer.append({"k": k, **rec})
        x = fista(A, b_s, x, n_inner, L, tvz, P.zr, S, hist, tag=f"o{k}")
    with torch.no_grad():
        m = A(x)
        dl_final = float(torch.mean((m - b_s) ** 2))
        dl_final_orig = float(torch.mean((m - b0) ** 2))
        del m
    del b_s
    info = {"tvz": tvz, "n_outer": n_outer, "max_shift_px": max_shift, "n_cg": n_cg, "n_inner": n_inner,
            "smooth_sigma": sigma, "shift_model": model, "whiten": whiten, "L": L, "norm2_AS": norm2,
            "sigma2_est": P.sigma2_est, "e_vox": list(P.e_vox), "rot_deg": list(P.rot_deg),
            "dl_final_shifted": dl_final, "dl_final_vs_unshifted_data": dl_final_orig, "outer": outer,
            "shift_planes": _plane_summary(cum, npl), "n_per_plane": list(npl), **shift_lists(P, cum)}
    return {"x": x, "info": info, "history": hist}


def shift_step(m, b0, b_s, cum, npl, search, whiten, model, sigma, max_shift, tag="posref"):
    """One shift update against the model projections m: estimate the residual shift of b_s, constrain it
    (shift_model), accumulate, remove the global mean, cap, resample b0 once. Returns (new b_s, cum, record)."""
    dl_orig = float(torch.mean((m - b0) ** 2))
    dl_before = float(torch.mean((m - b_s) ** 2))
    res, q = estimate_shifts(m, b_s, search, whiten)
    res = shift_model(res, npl, model, sigma)
    cum = cum + res
    cum = cum - cum.mean(dim=0, keepdim=True)
    cum, frac_cap = _cap(cum, max_shift)
    del b_s
    b_s = shift_images(b0, -cum)  # b0(r) ~ m(r - cum)  ->  b_s(r) = b0(r + cum) ~ m(r)
    dl_after = float(torch.mean((m - b_s) ** 2))
    rec = {"dl_orig": dl_orig, "dl_before": dl_before, "dl_after_shift": dl_after,
           "res_rms_px": float(res.pow(2).sum(1).mean().sqrt()), "res_max_px": float(res.norm(dim=1).max()),
           "cum_rms_px": float(cum.pow(2).sum(1).mean().sqrt()), "frac_capped": frac_cap,
           "peak_q_median": float(q.median()), "planes": _plane_summary(cum, npl)}
    print(f"{tag} shifts: data {dl_before:.4e} -> {dl_after:.4e} (orig {dl_orig:.4e}), res rms "
          f"{rec['res_rms_px']:.3f} px, cum rms {rec['cum_rms_px']:.3f} px, capped {frac_cap:.2f}", flush=True)
    return b_s, cum, rec


def shift_lists(P, cum):
    """info entries shift_dy_px / shift_dx_px = total shift relative to the CACHED data (any shift that
    run_zoo's correct_from already applied plus this run's cum; Fourier shifts compose additively)."""
    tot = cum if P.shifts is None else P.shifts + cum
    c = tot.cpu().numpy()
    return {"shift_dy_px": [round(float(v), 4) for v in c[:, 0]],
            "shift_dx_px": [round(float(v), 4) for v in c[:, 1]]}
