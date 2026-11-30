"""Reconstruct one run-3 (261113, glass-fibre bar, M_arg 9.5, single 21 x 21 tile) volume.

The bar is ~30 mm long along the beam, so every ray crosses glass far outside the slab of interest.
Model (long-rod sim variant c, extended for beam hardening):
  b = -ln T  ~  g(L_out) + g'(L_out) * A_slab x
  L_out   = path length through the bar OUTSIDE the slab (known bar prism: 2D cross-section S extruded
            from the upstream end face d_up to d_up + bar_len, depth d in mm, + = towards the detector);
  g(L)    = -ln T of a uniform bar of path L: c0 - ln sum_k w_k exp(-mu_k L) (K = 3, concave, g' falls
            monotonically) fitted to all rays against L_tot = L_out + L_slab (one material, polychromatic:
            measured ~2.35 at 30 mm vs ~1.2 at ~6 mm);
  x       = attenuation relative to the bar mean (bar ~ 1, air 0) in the slab block, CG with beam-axis
            smoothing (run-2 units of --wz-real) as in recon261008.py.
So the solve is weighted: (D A_slab) x = r, D = g'(L_out)/dref, r = (b - g(L_out))/dref, dref = median g'
over rays through the slab (no division of the data by a small slope).
Pass 1: S = rectangle from the refocus edges (args), box support. Pass 2: S re-estimated from the pass-1
depth-mean (threshold 0.5, holes filled, largest component), g refitted, support = S dilated.

Geometry: commanded plen_grid positions (no poslogs): k = iz*21 + iy, ky = iy-10, kz = iz-10,
ys-ys_c = 2*ky, zs-zs_c = 2*kz (19 mm / 9.5), yd = 19*ky, zd = 19*kz; cone_vectors_mm of the long-rod sim
(= recon261008.py in mm). ASTRA X = lab z (array dim 2, detector cols), Y = lab y (dim 1, rows), Z = beam.

Outputs in --out/<run>/: summary.json, slices.npz, mask_pass{1,2}.npy, recon.npy (float16, pass 2),
pass1_mean.npy.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import ndimage as ndi

import matplotlib  # before torch (CXXABI on DTU HPC conda envs)

matplotlib.use("Agg")

PX = 0.055
DET = 256


def load_b(data, vol, exp, gfac, badpix):
    F = np.load(os.path.join(data, "flats.npy")).astype(np.float32)
    P = np.load(os.path.join(data, f"{vol}.npy")).astype(np.float32)
    bad = np.load(os.path.join(data, badpix))
    wgood = ndi.gaussian_filter((~bad).astype(np.float32), 1.5)
    s = exp / 60.0 * gfac
    projs, geo = [], []
    for iz in range(21):
        for iy in range(21):
            a = -np.log(np.clip(P[iz, iy] / np.maximum(F[iz, iy] * s, 0.1), 1e-3, None))
            fill = ndi.gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(wgood, 1e-6)
            a[bad] = fill[bad]
            projs.append(a)
            ky, kz = iy - 10, iz - 10
            geo.append([2.0 * ky, 2.0 * kz, 19.0 * ky, 19.0 * kz])
    return np.stack(projs, axis=1).astype(np.float32), np.array(geo, np.float64)


def rect_mask(n, vox, cz, cy, wz, wy):
    c = (np.arange(n) - (n - 1) / 2.0) * vox
    return ((np.abs(c[None, :] - cz) <= wz / 2) & (np.abs(c[:, None] - cy) <= wy / 2)).astype(np.float32)  # (y, z)


def pool_mask(S, f):
    n = S.shape[0] // f * f
    return S[:n, :n].reshape(n // f, f, n // f, f).mean((1, 3)).astype(np.float32)


class PlaneStack:
    """Outer bar as thin planes perpendicular to the beam (depth z_j, thickness dz, n x n grid of pitch p mm,
    centred on the axis). Forward: for every view and detector pixel, bilinear sample of each plane at the ray
    crossing, times dz * |P - S| / |P_z - S_z|, summed over planes. Adjoint = exact transpose (grid_sample
    backward), so CG sees a symmetric operator. Same frame as the ASTRA cone_vec vectors: X = array dim 2,
    Y = dim 1, Z = beam; detector pixel (row i, col j) centre = d + (j - N/2 + 0.5) u + (i - N/2 + 0.5) v."""

    def __init__(self, vecs, z_c, dz, n, p, det=256, chunk=64):
        import torch
        self.V = torch.tensor(vecs, dtype=torch.float64, device="cuda")
        self.z = torch.tensor(z_c, dtype=torch.float32, device="cuda")
        self.dz, self.n, self.p, self.det, self.chunk = float(dz), int(n), float(p), int(det), int(chunk)
        self.vol_shape = (len(z_c), n, n)
        self.jj = (torch.arange(det, dtype=torch.float64, device="cuda") - det / 2 + 0.5)

    def _view(self, k):
        import torch
        S, D, U, W = self.V[k, 0:3], self.V[k, 3:6], self.V[k, 6:9], self.V[k, 9:12]
        P = D[None, None] + self.jj[None, :, None] * U[None, None] + self.jj[:, None, None] * W[None, None]
        R = (P - S[None, None]).float()  # (rows, cols, 3)
        sec = (torch.linalg.norm(R, dim=-1) / R[..., 2].abs()) * self.dz
        return S.float(), R, sec

    def _grid(self, S, R, zs):
        import torch
        t = (zs[:, None, None] - S[2]) / R[None, ..., 2]
        X = S[0] + t * R[None, ..., 0]
        Y = S[1] + t * R[None, ..., 1]
        s = 2.0 / ((self.n - 1) * self.p)
        return torch.stack([X * s, Y * s], -1)  # grid_sample: x -> width (dim 2), y -> height (dim 1)

    def __call__(self, x):
        import torch
        import torch.nn.functional as F
        out = torch.zeros((self.det, len(self.V), self.det), dtype=torch.float32, device="cuda")
        for k in range(len(self.V)):
            S, R, sec = self._view(k)
            acc = None
            for j0 in range(0, len(self.z), self.chunk):
                zs = self.z[j0:j0 + self.chunk]
                y = F.grid_sample(x[j0:j0 + self.chunk, None], self._grid(S, R, zs), mode="bilinear",
                                  padding_mode="zeros", align_corners=True).sum(0)[0]
                acc = y if acc is None else acc.add_(y)
            out[:, k, :] = acc * sec
        return out

    def T(self, y):
        import torch
        g = torch.zeros(self.vol_shape, dtype=torch.float32, device="cuda")
        for k in range(len(self.V)):
            S, R, sec = self._view(k)
            go = (y[:, k, :] * sec)[None, None]
            for j0 in range(0, len(self.z), self.chunk):
                zs = self.z[j0:j0 + self.chunk]
                m = len(zs)
                inp = g[j0:j0 + m, None]
                gi, _ = torch.ops.aten.grid_sampler_2d_backward(go.expand(m, 1, -1, -1).contiguous(), inp,
                                                                self._grid(S, R, zs), 0, 0, True, [True, False])
                g[j0:j0 + m] += gi[:, 0]
        return g


def _unpack(p, K):
    c0 = p[0]
    w = np.exp(np.concatenate([[0.0], p[1:K]]))
    w = w / w.sum()
    mu = np.log1p(np.exp(p[K:2 * K]))  # softplus, > 0
    return c0, w, mu


def g_np(p, K, L):
    c0, w, mu = _unpack(p, K)
    return c0 - np.log(np.sum(w[None] * np.exp(-mu[None] * L[:, None]), 1))


def fit_g(b, L, K, n_sample, rng):
    """Polychromatic bar: g(L) = c0 - ln sum_k w_k exp(-mu_k L) (K components, w_k > 0, mu_k > 0), so g is
    concave and g' falls monotonically from sum w mu to min mu. Robust (soft-L1) fit on a random ray sample."""
    from scipy.optimize import least_squares
    idx = rng.choice(b.size, size=min(n_sample, b.size), replace=False)
    bb, ll = b.ravel()[idx].astype(np.float64), L.ravel()[idx].astype(np.float64)
    mu0 = np.geomspace(0.03, 1.0, K)
    p0 = np.concatenate([[0.0], np.zeros(K - 1), np.log(np.expm1(mu0))])
    sol = least_squares(lambda p: g_np(p, K, ll) - bb, p0, loss="soft_l1", f_scale=0.05, max_nfev=400)
    r = g_np(sol.x, K, ll) - bb
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    edges = np.linspace(0, ll.max() + 1e-6, 16)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ll >= lo) & (ll < hi)
        if m.sum() > 50:
            bins.append([float(lo), float(hi), int(m.sum()), float(np.mean(r[m])), float(np.std(r[m]))])
    c0, w, mu = _unpack(sol.x, K)
    return sol.x, {"c0": float(c0), "w": w.tolist(), "mu": mu.tolist(), "K": K, "resid_mad": float(mad),
                   "resid_rms": float(np.std(r)), "g_at": {str(x): float(g_np(sol.x, K, np.array([float(x)]))[0])
                                                          for x in (0, 2, 6, 10, 20, 30)}, "resid_by_L": bins}


def g_eval(p, K, L):
    import torch
    c0, w, mu = _unpack(p, K)
    e = [float(wk) * torch.exp(-float(mk) * L) for wk, mk in zip(w, mu)]
    s = sum(e)
    ds = sum(float(mk) * ek for mk, ek in zip(mu, e))
    return float(c0) - torch.log(s), ds / s


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--vol", required=True, help="V0..V3")
    p.add_argument("--exp", type=float, required=True)
    p.add_argument("--gfac", type=float, required=True, help="per-volume source factor (centre flats)")
    p.add_argument("--badpix", default="badpix.npy")
    p.add_argument("--sdd", type=float, default=1124.46)
    p.add_argument("--mag", type=float, default=9.5)
    p.add_argument("--vox-um", type=float, default=5.0)
    p.add_argument("--lat-mm", type=float, default=1.7)
    p.add_argument("--slab-mm", type=float, default=1.2)
    p.add_argument("--depth-c-mm", type=float, default=0.0, help="slab centre depth")
    p.add_argument("--bar-up-mm", type=float, required=True, help="upstream end face depth (V3 -5.5)")
    p.add_argument("--bar-len-mm", type=float, default=30.0)
    p.add_argument("--rect", required=True, help="cz,cy,wz,wy in mm (pass-1 cross-section)")
    p.add_argument("--outer-lat-um", type=float, default=10.0)
    p.add_argument("--outer-dz-mm", type=float, default=0.05)
    p.add_argument("--K", type=int, default=3, help="exponential components of the bar transmission model")
    p.add_argument("--outer-model", choices=["uniform", "prism", "free"], default="prism",
                   help="prism: add free lateral maps P0 + (d/10 mm) P1 for the bar outside the slab; free: pass 1 "
                        "prism, pass 2 free coarse voxels (outer lateral grid x --free-dz-mm) over the whole bar")
    p.add_argument("--free-dz-mm", type=float, default=0.25)
    p.add_argument("--free-lat-um", type=float, default=10.0, help="lateral voxel of the free outer blocks")
    p.add_argument("--free-dss", type=int, default=1, help="ASTRA DetectorSuperSampling of the free outer blocks")
    p.add_argument("--free-op", choices=["astra", "plane"], default="astra",
                   help="plane: matched thin-plane projector (exact adjoint) for the free outer blocks")
    p.add_argument("--test-planeop", action="store_true", help="compare PlaneStack with ASTRA and check adjointness")
    p.add_argument("--view-parity", type=int, default=-1, help="0/1: use only checkerboard half of the views")
    p.add_argument("--wls", action="store_true", help="Poisson-weighted least squares (1/var per ray)")
    p.add_argument("--max-l-mm", type=float, default=0.0, help="drop rays with bar path > this (0 = keep all)")
    p.add_argument("--drop-center-r", type=float, default=-1.0,
                   help="drop views with grid radius sqrt(ky^2 + kz^2) <= this (steps); -1 keeps all")
    p.add_argument("--crop-px", type=int, default=0, help="drop a detector border band of this width (px)")
    p.add_argument("--bg-grid", type=int, default=0, help="pass 2 (free model): smooth per-view background, g x g grid")
    p.add_argument("--wall-max-mm", type=float, default=0.0, help="drop rays whose bar path changes more than this")
    p.add_argument("--wall-tol-um", type=float, default=10.0, help="wall displacement for --wall-max-mm")
    p.add_argument("--view-shifts", default=None, help=".npy (n_views, 2) detector shifts in px (row, col)")
    p.add_argument("--free-wz", type=float, default=0.0, help="beam-axis smoothing weight of the free outer blocks")
    p.add_argument("--ridge", type=float, default=0.0, help="pass 2: ridge on the slab deviation from the bar mean")
    p.add_argument("--prism-smooth", type=float, default=0.0, help="pass 2: lateral smoothness weight on the prism maps")
    p.add_argument("--wz-real", type=float, default=2e7)
    p.add_argument("--wlat-real", type=float, default=0.0,
                   help="pass 2: lateral (y, z) squared-gradient weight of the slab, run-2 units as --wz-real")
    p.add_argument("--n-iter", type=int, default=300)
    p.add_argument("--n-iter-pass1", type=int, default=40)
    p.add_argument("--support-dil-um", type=float, default=30.0)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)

    import torch
    from phantom_sim.run_plenoptic_longrod import (cone_vectors_mm, make_op, free_op, VolBlock, solve_cg_blocks,
                                                   calibrate_adjoint, core_stats, wz_mm)

    if a.smoke:
        a.vox_um, a.outer_lat_um, a.outer_dz_mm, a.n_iter, a.n_iter_pass1 = 20.0, 40.0, 0.5, 3, 3
    out = os.path.join(a.out, a.run)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{a.run}] {m}", flush=True)

    b_np, geo = load_b(a.data, a.vol, a.exp, a.gfac, a.badpix)
    b = torch.tensor(b_np, device="cuda")
    del b_np
    vecs = cone_vectors_mm(geo, a.sdd, a.mag, PX)
    shifts_in = np.zeros((geo.shape[0], 2))
    if a.view_shifts:  # (n_views, 2) detector shifts in pixels (row, col): content seen +s px from the model
        shifts_in = np.load(a.view_shifts).astype(np.float64)
        vecs[:, 3] -= shifts_in[:, 1] * PX  # detector centre along u (cols, lab z)
        vecs[:, 4] -= shifts_in[:, 0] * PX  # along v (rows, lab y)
        log(f"view shifts applied: rms row {np.sqrt(np.mean(shifts_in[:, 0] ** 2)):.3f} col "
            f"{np.sqrt(np.mean(shifts_in[:, 1] ** 2)):.3f} px")
    vox = a.vox_um / 1000.0
    n_lat = int(round(a.lat_mm / vox / 2)) * 2
    nzs = int(round(a.slab_mm / vox))
    z_lo_s = a.depth_c_mm - nzs * vox / 2.0
    z_hi_s = z_lo_s + nzs * vox
    d_dn = a.bar_up_mm + a.bar_len_mm
    assert a.bar_up_mm < z_lo_s and z_hi_s < d_dn, "slab must lie inside the bar"
    log(f"data {tuple(b.shape)}, b range {float(b.min()):.3f}..{float(b.max()):.3f}; slab ({nzs},{n_lat},{n_lat}) "
        f"vox {a.vox_um} um, depth {z_lo_s:.3f}..{z_hi_s:.3f}; bar {a.bar_up_mm:.2f}..{d_dn:.2f} mm")

    A = make_op(vecs, (nzs, n_lat, n_lat), (vox, vox, vox), z_lo_s, DET)
    cadj = calibrate_adjoint(A)
    olat = a.outer_lat_um / 1000.0
    f = int(round(olat / vox))
    n_olat = n_lat // f
    outer = []  # (operator, n slices, slice-centre depth / 10 mm, adjoint ratio)
    for lo, hi in ((a.bar_up_mm, z_lo_s), (z_hi_s, d_dn)):
        n = max(1, int(np.ceil((hi - lo) / a.outer_dz_mm)))
        Ao = make_op(vecs, (n, n_olat, n_olat), ((hi - lo) / n, olat, olat), lo, DET)
        dc = torch.tensor((lo + (np.arange(n) + 0.5) * (hi - lo) / n) / 10.0, dtype=torch.float32, device="cuda")
        outer.append((Ao, n, dc, calibrate_adjoint(Ao)))
    log(f"operators ready, adjoint ratio {cadj:.4f}, outer blocks {[o[1] for o in outer]} x {n_olat}^2, "
        f"outer adjoint ratios {[round(o[3], 4) for o in outer]}")
    free_ops = []  # pass 2 of --outer-model free: free coarse voxels over the whole bar outside the slab
    flat_ = a.free_lat_um / 1000.0
    ff = int(round(flat_ / vox))
    n_flat = n_lat // ff
    if a.outer_model == "free":
        import astra
        from phantom_sim.geometry import XrayOperator
        from phantom_sim.run_plenoptic_longrod import block_extents
        for lo, hi in ((a.bar_up_mm, z_lo_s), (z_hi_s, d_dn)):
            n = max(1, int(np.ceil((hi - lo) / a.free_dz_mm)))
            if a.free_op == "plane":
                Ao = PlaneStack(vecs, lo + (np.arange(n) + 0.5) * (hi - lo) / n, (hi - lo) / n, n_flat, flat_, DET)
                free_ops.append((Ao, n, 1.0))
                continue
            ex = block_extents((n, n_flat, n_flat), ((hi - lo) / n, flat_, flat_), lo)
            vg = astra.create_vol_geom(n_flat, n_flat, n, *ex)
            pg = astra.create_proj_geom("cone_vec", DET, DET, vecs)
            pid = astra.create_projector("cuda3d", pg, vg, {"VoxelSuperSampling": 1,
                                                             "DetectorSuperSampling": a.free_dss})
            Ao = XrayOperator(pid)
            free_ops.append((Ao, n, calibrate_adjoint(Ao)))
        log(f"free outer blocks {[o[1] for o in free_ops]} slices of {a.free_dz_mm} mm x {n_flat}^2 at {a.free_lat_um} um, "
            f"DSS {a.free_dss}, ratios {[round(o[2], 4) for o in free_ops]}")

    def prism_fwd(P, D):
        """Outer bar deviation: lateral maps P0 + (d / 10 mm) P1 extruded over both outer blocks."""
        q = None
        for Ao, n, dc, _ in outer:
            t = Ao((P[0][None] + dc[:, None, None] * P[1][None]).contiguous())
            q = t if q is None else q.add_(t)
        return q.mul_(D)

    def prism_adj(y, D):
        yd = y * D
        g = torch.zeros((2, n_olat, n_olat), dtype=torch.float32, device="cuda")
        for Ao, n, dc, co in outer:
            bt = Ao.T(yd).mul_(co)
            g[0] += bt.sum(0)
            g[1] += (bt * dc[:, None, None]).sum(0)
            del bt
        return g

    def path_lengths(S):
        So = torch.tensor(pool_mask(S, f), device="cuda")
        Lo = None
        for Ao, n, *_ in outer:
            q = Ao(So[None].expand(n, -1, -1).contiguous())
            Lo = q if Lo is None else Lo.add_(q)
        Ls = A(torch.tensor(S, device="cuda")[None].expand(nzs, -1, -1).contiguous())
        return Lo, Ls

    rng = np.random.default_rng(0)

    def prep(S, tag):
        """Residual r = b - g(L_out) and per-ray weight D = g'(L_out) / median over rays through the slab,
        so that r ~ D * A x * dref with x relative to the bar's mean attenuation (dref = that median)."""
        Lo, Ls = path_lengths(S)
        Lt = Lo + Ls
        pg, ginfo = fit_g(b.cpu().numpy(), Lt.cpu().numpy(), a.K, 400_000, rng)
        g, dg = g_eval(pg, a.K, Lo)
        thru = Ls > 0.5 * float(Ls.max())
        dref = float(torch.median(dg[thru]))
        D = dg / dref
        r = (b - g) / dref
        if a.wall_max_mm > 0:  # drop rays whose bar path changes > wall_max when the walls move +- wall_tol
            it_ = max(1, int(round(a.wall_tol_um / a.vox_um)))
            Se = ndi.binary_erosion(S > 0.5, iterations=it_).astype(np.float32)
            Sd = ndi.binary_dilation(S > 0.5, iterations=it_).astype(np.float32)
            Le = sum(path_lengths(Se))
            Ld = sum(path_lengths(Sd))
            W = ((Ld - Le) < a.wall_max_mm).float()
            D.mul_(W)
            r.mul_(W)
            ginfo["wall_dropped_frac"] = float(1.0 - W.mean())
            ginfo["wall_dropped_central_view"] = float(1.0 - W[:, 220, :].mean())
            log(f"{tag}: wall-sensitive rays dropped {ginfo['wall_dropped_frac']:.4f} (central view "
                f"{ginfo['wall_dropped_central_view']:.4f})")
            del Le, Ld, W
        ginfo.update(L_tot_max=float(Lt.max()), L_tot_central=float(Lt[:, 220, :][96:160, 96:160].mean()),
                     L_slab_max=float(Ls.max()), dg_range=[float(dg.min()), float(dg.max())], dref=dref,
                     D_range_slab=[float(D[thru].min()), float(D[thru].max())])
        log(f"{tag}: g w {np.round(ginfo['w'], 3).tolist()} mu {np.round(ginfo['mu'], 4).tolist()} c0 {ginfo['c0']:.3f}, "
            f"g(6,30) {ginfo['g_at']['6']:.3f},{ginfo['g_at']['30']:.3f}, resid mad {ginfo['resid_mad']:.4f}, "
            f"L_tot central {ginfo['L_tot_central']:.2f}, g' {np.round(ginfo['dg_range'], 4).tolist()}, dref {dref:.4f}, "
            f"D in slab {np.round(ginfo['D_range_slab'], 3).tolist()}")
        del Lo, Ls, Lt, g, dg, thru
        if a.drop_center_r >= 0:  # drop whole views near the grid centre (longest traversal of the bar)
            kv = np.arange(D.shape[1])
            rad = np.hypot(kv // 21 - 10, kv % 21 - 10)
            keepv = torch.tensor((rad > a.drop_center_r).astype(np.float32), device="cuda")
            D.mul_(keepv[None, :, None])
            r.mul_(keepv[None, :, None])
            ginfo["views_dropped"] = int((rad <= a.drop_center_r).sum())
            log(f"{tag}: dropped {ginfo['views_dropped']} central views (grid radius <= {a.drop_center_r})")
        if a.max_l_mm > 0 or a.crop_px > 0:  # cut rays out of the fit (weight 0, no padding needed)
            Lo2, Ls2 = path_lengths(S)
            keep = torch.ones_like(D)
            if a.max_l_mm > 0:
                keep.mul_(((Lo2 + Ls2) <= a.max_l_mm).float())
            if a.crop_px > 0:
                c_ = a.crop_px
                keep[:c_] = 0
                keep[-c_:] = 0
                keep[:, :, :c_] = 0
                keep[:, :, -c_:] = 0
            D.mul_(keep)
            r.mul_(keep)
            ginfo["cut_frac"] = float(1.0 - keep.mean())
            ginfo["cut_frac_central"] = float(1.0 - keep[:, 220, :].mean())
            log(f"{tag}: cut rays (L > {a.max_l_mm} mm, border {a.crop_px} px): {ginfo['cut_frac']:.3f} of all, "
                f"{ginfo['cut_frac_central']:.3f} of the central view")
            del Lo2, Ls2, keep
        if a.wls:  # statistical weights: var(b) = 1/P + 1/F (Poisson, projection and its own flat), mean 1
            Fc = np.load(os.path.join(a.data, "flats.npy")).astype(np.float32)
            Pc = np.load(os.path.join(a.data, f"{a.vol}.npy")).astype(np.float32)
            var = 1.0 / np.maximum(Pc, 1.0) + 1.0 / np.maximum(Fc, 1.0)  # (21, 21, rows, cols)
            var = np.transpose(var.reshape(-1, DET, DET), (1, 0, 2))  # (rows, views, cols)
            wv = torch.tensor(1.0 / var, device="cuda")
            used = D > 0
            wv = wv / wv[used].mean()
            sw = torch.sqrt(wv)
            D.mul_(sw)
            r.mul_(sw)
            ginfo["wls_weight_range"] = [float(wv[used].min()), float(wv[used].max())]
            del Fc, Pc, var, wv, sw
        if a.view_parity >= 0:  # split-half test: keep views with (iz + iy) % 2 == parity (checkerboard)
            keep = torch.tensor([float(((k // 21) + (k % 21)) % 2 == a.view_parity) for k in range(D.shape[1])],
                                device="cuda")
            D.mul_(keep[None, :, None])
            r.mul_(keep[None, :, None])
            ginfo["n_views_kept"] = int(keep.sum())
        return r, D, ginfo

    from phantom_sim.fastrecon import n_diffs, sqtv_grad

    class SlabBlock(VolBlock):
        """Slab with the beam-axis penalty plus an optional ridge  ridge * mean over the support of u^2
        (u = deviation from the bar mean when the base x0 = S2 is subtracted from the data)."""

        def __init__(self, *args, ridge=0.0, wlat=0.0, **kw):
            super().__init__(*args, **kw)
            self.ridge = float(ridge)
            self.wlat = float(wlat)
            self.nsup = float(self.disc.sum()) * self.shape[0]

        def penalty(self, x):
            g, v = super().penalty(x)
            if self.wlat:  # lateral squared-gradient smoothness (y, z), same units as the beam-axis weight
                gl, vl = sqtv_grad(x, (0.0, self.wlat, self.wlat), n_diffs(self.shape))
                g = gl if g is None else g.add_(gl)
                v = v + vl
            if self.ridge:
                gr = x * (2.0 * self.ridge / self.nsup)
                g = gr if g is None else g.add_(gr)
                v = v + self.ridge * float(torch.sum(x * x)) / self.nsup
            return g, v

    class PrismBlock(VolBlock):
        """Outer-bar maps with an optional lateral smoothness  w * sum(diff^2) / N  along y and z."""

        def penalty(self, x):
            if not self.w:
                return None, 0.0
            return sqtv_grad(x, (0.0, self.w, self.w), n_diffs(self.shape))

    import torch.nn.functional as Fnn
    nv = len(vecs)

    def bg_fwd(Bk, Mk):
        """Smooth per-view additive background (halo / off-focal floor, row-dependent spectrum, offsets):
        a g x g grid per view, bilinear to the detector, only on rays in use (Mk)."""
        up = Fnn.interpolate(Bk[:, None], size=(DET, DET), mode="bilinear", align_corners=True)[:, 0]
        return up.permute(1, 0, 2).mul(Mk)

    def bg_adj(y, Mk):
        with torch.enable_grad():
            Bv = torch.zeros((nv, a.bg_grid, a.bg_grid), device="cuda", requires_grad=True)
            (gr,) = torch.autograd.grad(bg_fwd(Bv, Mk), Bv, grad_outputs=y)
        return gr

    def solve(r, D, sup2d, n_iter, tag, ridge=0.0, psmooth=0.0, free_sup=None):
        blks = [SlabBlock("slab", (nzs, n_lat, n_lat), lambda x: A(x).mul_(D), lambda y: A.T(y * D).mul_(cadj), sup2d,
                          np.ones(nzs, bool), wz_mm(a.wz_real, vox), False, "cuda", ridge=ridge,
                          wlat=wz_mm(a.wlat_real, vox) if tag == "pass2" else 0.0)]
        if free_sup is not None:
            for k, (Ao, n, co) in enumerate(free_ops):
                blks.append(VolBlock(f"free{k}", (n, n_flat, n_flat), lambda x, Ao=Ao: Ao(x).mul_(D),
                                     lambda y, Ao=Ao, co=co: Ao.T(y * D).mul_(co), free_sup, np.ones(n, bool),
                                     a.free_wz, False, "cuda"))
        elif a.outer_model in ("prism", "free"):
            blks.append(PrismBlock("prism", (2, n_olat, n_olat), lambda P: prism_fwd(P, D), lambda y: prism_adj(y, D),
                                   np.ones((n_olat, n_olat), np.float32), np.ones(2, bool), psmooth, False, "cuda"))
        if a.bg_grid > 0 and free_sup is not None:
            Mk = (D > 0).float()
            blks.append(VolBlock("bg", (nv, a.bg_grid, a.bg_grid), lambda B: bg_fwd(B, Mk), lambda y: bg_adj(y, Mk),
                                 np.ones((a.bg_grid, a.bg_grid), np.float32), np.ones(nv, bool), 0.0, False, "cuda"))
        xs, info = solve_cg_blocks(blks, r, n_iter, tol=1e-4, log=None)
        log(f"{tag}: stop {info['stop_rule']} at it {info['stop_it']}, data loss {info['history']['data_loss'][-1]:.4g} "
            f"(start {info['history']['data_loss'][0]:.4g}, |r|^2 {float(torch.mean(r * r)):.4g})")
        return xs, info

    # pass 1: rectangle cross-section, box support
    cz, cy, wzr, wyr = (float(v) for v in a.rect.split(","))
    S1 = rect_mask(n_lat, vox, cz, cy, wzr, wyr)
    np.save(os.path.join(out, "mask_pass1.npy"), S1.astype(np.uint8))
    r, D, g1 = prep(S1, "pass1")
    xs1, i1 = solve(r, D, np.ones((n_lat, n_lat), np.float32), a.n_iter_pass1, "pass1")
    k0, k1 = int(0.1 * nzs), int(0.9 * nzs)
    m1 = xs1[0][k0:k1].mean(0).cpu().numpy()
    if a.outer_model in ("prism", "free"):  # outline from the bar model itself: rectangle + P0 at d = 0
        P0 = xs1[1][0].cpu().numpy()
        np.save(os.path.join(out, "prism_pass1.npy"), xs1[1].cpu().numpy().astype(np.float32))
        P0u = np.repeat(np.repeat(P0, f, 0), f, 1)
        m1 = S1[:P0u.shape[0], :P0u.shape[1]] + P0u
        if m1.shape != S1.shape:
            m1 = np.pad(m1, ((0, S1.shape[0] - m1.shape[0]), (0, S1.shape[1] - m1.shape[1])))
    np.save(os.path.join(out, "pass1_mean.npy"), m1.astype(np.float32))
    del xs1, r, D
    torch.cuda.empty_cache()

    # pass 2: cross-section = convex hull of the largest component of the pass-1 bar map > 0.5
    from skimage.morphology import convex_hull_image
    sm = ndi.gaussian_filter(m1, 2.0)
    S2 = ndi.binary_opening(sm > 0.5, iterations=3)
    lab, nlab = ndi.label(S2)
    if nlab > 1:
        S2 = lab == (1 + np.argmax(ndi.sum(S2, lab, range(1, nlab + 1))))
    if S2.any():
        S2 = convex_hull_image(S2)
    area1, area2 = float(S1.sum()) * vox ** 2, float(S2.sum()) * vox ** 2
    log(f"mask: rect area {area1:.4f} mm2, pass-1 area {area2:.4f} mm2, components {nlab}")
    if not (0.6 * area1 < area2 < 1.4 * area1):
        log("pass-1 mask implausible, keeping the rectangle")
        S2 = S1 > 0.5
    S2 = S2.astype(np.float32)
    np.save(os.path.join(out, "mask_pass2.npy"), S2.astype(np.uint8))
    sup = ndi.binary_dilation(S2 > 0.5, iterations=max(1, int(round(a.support_dil_um / a.vox_um)))).astype(np.float32)
    r, D, g2 = prep(S2, "pass2")
    fsup = None
    if a.outer_model == "free":
        fsup = (pool_mask(ndi.binary_dilation(S2 > 0.5, iterations=max(1, int(round(a.support_dil_um / a.vox_um))))
                          .astype(np.float32), ff) > 0).astype(np.float32)
    t1 = time.time()
    if a.ridge > 0:  # solve for u = x - S2 (bar mean = 1 inside the outline), ridge pulls u to 0
        x0 = torch.tensor(S2, device="cuda")[None].expand(nzs, -1, -1).contiguous()
        r0 = r - A(x0).mul_(D)
        xs2, i2 = solve(r0, D, sup, a.n_iter, "pass2", ridge=a.ridge, psmooth=a.prism_smooth, free_sup=fsup)
        xs2[0].add_(x0)
        del x0, r0
    else:
        xs2, i2 = solve(r, D, sup, a.n_iter, "pass2", psmooth=a.prism_smooth, free_sup=fsup)
    wall = time.time() - t1
    x = xs2[0]
    rr = A(x).mul_(D)
    if a.outer_model == "prism":
        rr.add_(prism_fwd(xs2[1], D))
        np.save(os.path.join(out, "prism.npy"), xs2[1].cpu().numpy().astype(np.float32))
    elif a.outer_model == "free":
        for k, ((Ao, n, co), xo) in enumerate(zip(free_ops, xs2[1:])):
            rr.add_(Ao(xo).mul_(D))
            np.save(os.path.join(out, f"free{k}.npy"), xo.cpu().numpy().astype(np.float16))
    if a.bg_grid > 0 and fsup is not None:
        rr.add_(bg_fwd(xs2[-1], (D > 0).float()))
        bgv = xs2[-1].cpu().numpy()
        np.save(os.path.join(out, "bg.npy"), bgv.astype(np.float32))
        log(f"background grid: rms {np.sqrt(np.mean(bgv ** 2)):.4f}, central view mean {bgv[220].mean():.4f} "
            f"(units of r = -ln T / dref)")
    del xs2
    # projection matching: per-view sub-pixel shift between the data and the model projection (high-pass,
    # bar interior); the next run applies shifts_in + shifts_meas (sign: content in the data sits +s px)
    from skimage.registration import phase_cross_correlation
    sh = np.zeros((rr.shape[1], 2))
    err = np.zeros(rr.shape[1])
    for k in range(rr.shape[1]):
        dv = r[48:208, k, 48:208].cpu().numpy()
        mv = rr[48:208, k, 48:208].cpu().numpy()
        dv = ndi.gaussian_filter(dv, 0.7) - ndi.gaussian_filter(dv, 6)
        mv = ndi.gaussian_filter(mv, 0.7) - ndi.gaussian_filter(mv, 6)
        sh[k], err[k], _ = phase_cross_correlation(dv, mv, upsample_factor=20, normalization=None)
    np.save(os.path.join(out, "shifts_meas.npy"), sh)
    np.save(os.path.join(out, "shifts_total.npy"), shifts_in + sh)
    log(f"projection matching: shift rms row {np.sqrt(np.mean(sh[:, 0] ** 2)):.3f} col "
        f"{np.sqrt(np.mean(sh[:, 1] ** 2)):.3f} px, max |s| {np.abs(sh).max():.2f} px, "
        f"mean {sh.mean(0).round(3).tolist()}")
    rr.sub_(r)
    res = float(torch.sqrt(torch.mean(rr ** 2)))
    # residual maps for diagnosis: central and one corner view, and rms per view
    np.savez_compressed(os.path.join(out, "resid.npz"), central=rr[:, 220, :].cpu().numpy(),
                        corner=rr[:, 0, :].cpu().numpy(), r_central=r[:, 220, :].cpu().numpy(),
                        rms_view=torch.sqrt(torch.mean(rr ** 2, (0, 2))).cpu().numpy())
    xr = x.cpu().numpy()
    del x, r, D, rr

    zs = np.linspace(int(0.1 * nzs), int(0.9 * nzs), 5).astype(int)
    sl = {f"xy_{k}": xr[k] for k in zs}
    sl["xz_mid"] = xr[:, n_lat // 2, :]
    sl["yz_mid"] = xr[:, :, n_lat // 2]
    sl["mean_core"] = xr[k0:k1].mean(0)
    np.savez_compressed(os.path.join(out, "slices.npz"), zs=zs, depth_mm=z_lo_s + (zs + 0.5) * vox, **sl)
    ero = ndi.binary_erosion(S2 > 0.5, iterations=max(1, int(round(40 / a.vox_um))))
    core = xr[k0:k1][:, ero]
    stats = core_stats(core) if core.size > 1000 else {}
    np.save(os.path.join(out, "recon.npy"), xr.astype(np.float16))
    summ = {"args": vars(a), "geometry": {"n_lat": n_lat, "nzs": nzs, "z_lo_slab": z_lo_s, "bar_dn": d_dn,
                                          "adjoint_ratio": cadj},
            "g_pass1": g1, "g_pass2": g2, "mask_area_mm2": {"rect": area1, "pass1": area2},
            "pass1": {"stop": i1["stop_rule"], "it": i1["stop_it"]},
            "pass2": {"stop": i2["stop_rule"], "it": i2["stop_it"], "solve_s": wall, "rms_resid": res,
                      "history": i2["history"]},
            "stats_core": stats, "total_s": time.time() - t0}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1, default=float)
    log(f"done in {time.time() - t0:.0f} s, rms resid {res:.4f}, stats {json.dumps(stats)}")
    free_op(A)
    for Ao, *_ in outer + [o for o in free_ops if not isinstance(o[0], PlaneStack)]:
        free_op(Ao)


if __name__ == "__main__":
    main()
