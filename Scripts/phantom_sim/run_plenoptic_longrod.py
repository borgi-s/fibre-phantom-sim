"""CLI: can a 1 mm slab in the middle of a LONG glass-fibre rod be reconstructed as well as a 1 mm cube?

Spec: Plenoptics_longrod_sim_plan_2026-10-19.md (beamtime run 2 geometry: SDD 1124.46 mm, M 22.8,
21 x 21 detector grid at 19 mm pitch, sample following the grid, 2 x 2 tiles of +-0.225 mm, 1764 views).

Phantom: ONE fibre configuration for the whole rod (radius 500 um, 15 +/- 2 um glass fibres, fvf 0.50,
fibres along the beam). The cross-section is packed once (run_plenoptic_tiled.pack_cross_section) and
anchored at the slab centre (z = 0); the fibres then wander by a random walk of one waypoint per mm
(N(0, 15 um) per axis per waypoint, independent per fibre, walked outward from z = 0 in both directions,
Catmull-Rom interpolated in um). The centre of every fibre is a function of z in um, so the slab at 2 um
and the outer rod at 10 um use the very same fibres, and the slab is identical for every rod length
(the control L = 1 mm is exactly the slab of the longer rods). Walks are not re-packed (as specified);
fibres may touch or cross, and the rod disc clips anything that leaves it.

Forward model: physical-unit ASTRA volumes (vol_geom extents in mm, cone_vec vectors in mm as in
beamtime_261012/recon261008.py cone_vectors, NOT divided by the voxel size). Projection = sum of block
projections in units of integral mu dl (mu in 1/mm). Noise N0 = none; N1 = Poisson with counts
3100 x exp(-p_1mm), p_1mm the projection of the 1 mm slab; the noise realisation (-log(c/3100) - p_1mm) is
added to the full projection so the photon question stays that of the 1 mm rod for every L.

Reconstruction: CG on the normal equations of  mean((A x - b)^2) + sum_blocks w_k mean(dz x_k)^2,
composite operator (sum of block projections, adjoint = per-block backprojection), support mask per
block, objective plateau stop 1e-4 (cap --n-iter). Variants: a = slab only, b = slab + two outer blocks
(8 um lateral, 100 um along the beam) solved jointly, c = slab + one scalar times the projection of a
uniform rod over the outer length, control (L = 1) = slab only with known faces (no z-penalty across
z = +-0.5 mm, support limited to the rod length).

Module-level code is stdlib + numpy only; the GPU libraries are imported inside the functions that need
them (scipy and matplotlib first, torch after: CXXABI issue on the DTU cluster conda envs).

Usage (cluster, CUDA interpreter), one run per call:
    python -m phantom_sim.run_plenoptic_longrod --out res/L5_a_N0 --cache gtcache --length-mm 5 \
        --variant a --noise N0
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np

from phantom_sim.run_plenoptic_tiled import pack_cross_section

# ---------------------------------------------------------------------------- physical constants
SDD_MM = 1124.46
MAG = 22.8
PX_MM = 0.055
MU_GLASS = 0.62  # 1/mm
MU_RESIN = 0.35  # 1/mm
FVF = 0.50
COUNTS0 = 3100.0
REF_VOX_MM = 0.002  # run-2 unit of --wz-real (per-voxel volume units at 2 um)
WANDER_UM = 15.0
WAYPOINT_MM = 1.0
SLAB_HALF_MM = 0.5
CORE_HALF_MM = 0.4


@dataclass
class Cfg:
    """Sizes of one simulation (full spec or the tiny smoke test)."""

    rod_r_um: float = 500.0
    vox_um: float = 2.0  # slab voxel (isotropic) and lateral voxel of every GT / slab block
    outer_dz_um: float = 10.0  # GT outer rod along the beam
    rec_slab_shape: tuple = (650, 560, 560)
    rec_outer_lat_um: float = 8.0
    rec_outer_dz_um: float = 100.0
    pad_vox: int = 2
    det_n: int = 256
    px_mm: float = PX_MM
    grid_n: int = 21
    pitch_mm: float = 19.0
    tile_n: int = 2
    tile_off_mm: float = 0.225
    ss: int = 4
    d_mean_um: float = 15.0
    d_std_um: float = 2.0
    d_min_um: float = 11.0
    d_max_um: float = 19.0

    @property
    def gt_n_lat(self):
        return int(math.ceil(2.0 * self.rod_r_um / self.vox_um)) + self.pad_vox  # 502 at full size

    @property
    def gt_nz_slab(self):
        return int(round(2.0 * SLAB_HALF_MM * 1000.0 / self.vox_um))  # 500

    @property
    def rec_outer_n_lat(self):
        n = int(math.ceil(2.0 * self.rod_r_um / self.rec_outer_lat_um)) + 2 * self.pad_vox
        return n + (n % 2)  # even, centred on the beam axis (130 at full size)

    @staticmethod
    def smoke():
        return Cfg(rod_r_um=60.0, vox_um=10.0, outer_dz_um=50.0, rec_slab_shape=(130, 26, 26),
                   rec_outer_lat_um=20.0, rec_outer_dz_um=100.0, det_n=32, px_mm=0.44, grid_n=3)


# ---------------------------------------------------------------------------- fibres
class Fibres:
    """Fibre centres as a function of z (um): packed cross-section at z = 0 plus a waypoint random walk."""

    def __init__(self, base, radii, ctrl, kmax, rod_r_um):
        self.base = base  # (2, N) um
        self.radii = radii  # (N,) um
        self.ctrl = ctrl  # (K, 2, N) um, K = 2 kmax + 1, waypoint k at z = k * WAYPOINT_MM
        self.kmax = int(kmax)
        self.rod_r_um = float(rod_r_um)

    def centres_um(self, z_um):
        """Centres (m, 2, N) um at positions z_um (m,) um (Catmull-Rom, clamped to the waypoint range)."""
        u = np.asarray(z_um, dtype=np.float64) / (WAYPOINT_MM * 1000.0) + self.kmax
        return catmull_rom_at(self.ctrl, u)


def catmull_rom_at(Y, u):
    """Catmull-Rom of control points Y (K,2,N) at control-index positions u (m,) in [0, K-1]
    (same formula and end handling as run_plenoptic_waypoint._catmull_rom, arbitrary query points)."""
    K = Y.shape[0]
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, K - 1)
    seg = np.clip(np.floor(u).astype(np.int64), 0, K - 2)
    t = (u - seg)[:, None, None]
    p0, p1 = Y[np.clip(seg - 1, 0, K - 1)], Y[seg]
    p2, p3 = Y[np.clip(seg + 1, 0, K - 1)], Y[np.clip(seg + 2, 0, K - 1)]
    return 0.5 * (
        2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
    )


def build_fibres(length_mm, seed, cfg):
    """Pack once, then random-walk outward from z = 0. The first k steps of each side do not depend on the
    rod length, so every length shares the same fibres inside the slab (kmax = ceil(L/2) + 1 >= 2)."""
    base, radii = pack_cross_section(cfg.rod_r_um, FVF, cfg.d_mean_um, cfg.d_std_um, cfg.d_min_um,
                                     cfg.d_max_um, seed, 0.05)
    kmax = int(math.ceil(length_mm / 2.0)) + 1
    N = base.shape[1]
    ctrl = np.empty((2 * kmax + 1, 2, N))
    ctrl[kmax] = base
    for side, sgn in ((0, +1), (1, -1)):
        rng = np.random.default_rng([int(seed), 1000 + side])
        pos = base.copy()
        for k in range(1, kmax + 1):
            pos = pos + WANDER_UM * rng.standard_normal(pos.shape)
            ctrl[kmax + sgn * k] = pos
    return Fibres(base, radii, ctrl, kmax, cfg.rod_r_um)


# ---------------------------------------------------------------------------- rasteriser
def rod_subsample_mask(n, pix_um, ss, rod_r_um):
    """Boolean (n*ss, n*ss): sub-sample centres inside the rod disc (grid centred on 0)."""
    c0 = (n - 1) / 2.0
    pos = ((np.arange(n * ss) + 0.5) / ss - 0.5 - c0) * pix_um
    return (pos[:, None] ** 2 + pos[None, :] ** 2) <= rod_r_um**2


def rasterize_slice(cent, radii, pix_um, n, ss, rod_sub):
    """Glass coverage (n, n) float32 of one z slice, inside the rod disc.

    cent (2,N) um (index 0 = x = array dim 2, index 1 = y = array dim 1); each fibre is drawn only in a
    fixed-size window around it on the ss x ss sub-sample grid (vectorised over fibres); the union of
    fibres is a boolean sub-sample image, coverage = mean over the ss x ss sub-samples of a pixel (same
    sub-sample positions as phantom.voxelize_config)."""
    c0 = (n - 1) / 2.0
    ns = n * ss
    cx = cent[0] / pix_um + c0
    cy = cent[1] / pix_um + c0
    r = radii / pix_um
    W = int(math.ceil(2.0 * float(r.max()))) + 3
    px0 = np.floor(cx - float(r.max())).astype(np.int64) - 1
    py0 = np.floor(cy - float(r.max())).astype(np.int64) - 1
    off = np.arange(W * ss)
    sx = px0[:, None] * ss + off[None, :]  # (N, Ws) global sub-sample column index
    sy = py0[:, None] * ss + off[None, :]
    dx2 = ((sx + 0.5) / ss - 0.5 - cx[:, None]) ** 2
    dy2 = ((sy + 0.5) / ss - 0.5 - cy[:, None]) ** 2
    inside = (dy2[:, :, None] + dx2[:, None, :]) <= (r * r)[:, None, None]
    vx = (sx >= 0) & (sx < ns)
    vy = (sy >= 0) & (sy < ns)
    inside &= vy[:, :, None] & vx[:, None, :]
    flat = sy[:, :, None] * ns + sx[:, None, :]
    img = np.zeros(ns * ns, dtype=bool)
    img[flat[inside]] = True
    img &= rod_sub.ravel()
    return img.reshape(n, ss, n, ss).mean(axis=(1, 3), dtype=np.float32)


def rasterize_volume(fib, z_um, pix_um, n, ss, mu_res=MU_RESIN, mu_glass=MU_GLASS, verbose=False):
    """GT attenuation volume (nz, n, n) float32 (mu per mm) at the slice positions z_um (nz,) um;
    air outside the rod, resin inside, glass where a fibre is."""
    rod_sub = rod_subsample_mask(n, pix_um, ss, fib.rod_r_um)
    ns = n * ss
    f_rod = rod_sub.reshape(n, ss, n, ss).mean(axis=(1, 3), dtype=np.float32)
    vol = np.empty((len(z_um), n, n), dtype=np.float32)
    dmu = np.float32(mu_glass - mu_res)
    for i0 in range(0, len(z_um), 64):
        cents = fib.centres_um(z_um[i0:i0 + 64])
        for j in range(cents.shape[0]):
            cov = rasterize_slice(cents[j], fib.radii, pix_um, n, ss, rod_sub)
            vol[i0 + j] = np.float32(mu_res) * f_rod + dmu * cov
        if verbose and (i0 // 64) % 10 == 0:
            print(f"  raster {i0 + cents.shape[0]}/{len(z_um)}", flush=True)
    return vol


def slab_z_um(cfg):
    n = cfg.gt_nz_slab
    return (np.arange(n) + 0.5) * cfg.vox_um - SLAB_HALF_MM * 1000.0


def outer_z_um(length_mm, cfg, side):
    """Slice centres (um) of the GT outer block on side +1 / -1 (ascending z)."""
    n = int(round((length_mm / 2.0 - SLAB_HALF_MM) * 1000.0 / cfg.outer_dz_um))
    if side > 0:
        return SLAB_HALF_MM * 1000.0 + (np.arange(n) + 0.5) * cfg.outer_dz_um
    return -length_mm / 2.0 * 1000.0 + (np.arange(n) + 0.5) * cfg.outer_dz_um


def _cached(path, make):
    if path is not None and os.path.exists(path):
        return np.load(path)
    arr = make()
    if path is not None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, path)
    return arr


def gt_key(length_mm, seed, cfg):
    return f"L{length_mm:g}_s{seed}_R{cfg.rod_r_um:g}_v{cfg.vox_um:g}"


def load_fibres(length_mm, seed, cfg, cache):
    path = os.path.join(cache, f"fibres_{gt_key(length_mm, seed, cfg)}.npz") if cache else None
    if path and os.path.exists(path):
        z = np.load(path)
        return Fibres(z["base"], z["radii"], z["ctrl"], int(z["kmax"]), cfg.rod_r_um)
    fib = build_fibres(length_mm, seed, cfg)
    if path:
        os.makedirs(cache, exist_ok=True)
        np.savez(path, base=fib.base, radii=fib.radii, ctrl=fib.ctrl, kmax=fib.kmax)
    return fib


def gt_slab(fib, length_mm, seed, cfg, cache):
    path = os.path.join(cache, f"gt_slab_{gt_key(length_mm, seed, cfg)}.npy") if cache else None
    return _cached(path, lambda: rasterize_volume(fib, slab_z_um(cfg), cfg.vox_um, cfg.gt_n_lat, cfg.ss,
                                                  verbose=True))


def gt_outer(fib, length_mm, seed, cfg, cache, side):
    tag = "pos" if side > 0 else "neg"
    path = os.path.join(cache, f"gt_outer{tag}_{gt_key(length_mm, seed, cfg)}_dz{cfg.outer_dz_um:g}.npy") if cache else None
    return _cached(path, lambda: rasterize_volume(fib, outer_z_um(length_mm, cfg, side), cfg.vox_um,
                                                  cfg.gt_n_lat, cfg.ss, verbose=True))


# ---------------------------------------------------------------------------- geometry
def synth_motors(grid_n, pitch_mm, mag, tile_n, tile_off_mm):
    """Synthetic motor positions (n, 4) = ys, zs, yd, zd in mm; tile outer, then iz, then iy. The sample
    follows the detector grid: sample offset = grid offset / M; tiles add +-tile_off to the sample."""
    idx = np.arange(grid_n) - (grid_n - 1) // 2
    offs = [-tile_off_mm, tile_off_mm] if tile_n == 2 else [0.0]
    rows = []
    for ty in offs:
        for tz in offs:
            for iz in idx:
                for iy in idx:
                    rows.append([iy * pitch_mm / mag + ty, iz * pitch_mm / mag + tz, iy * pitch_mm, iz * pitch_mm])
    return np.array(rows, dtype=np.float64)


def cone_vectors_mm(geo, sdd, mag, px_mm=PX_MM, depth_off_mm=0.0, ys_c=0.0, zs_c=0.0):
    """ASTRA cone_vec vectors in mm (copy of beamtime_261012/recon261008.py cone_vectors WITHOUT the
    division by the voxel size). ASTRA X = lab z (array dim 2), Y = lab y (dim 1), Z = beam (dim 0)."""
    sod = sdd / mag
    n = len(geo)
    v = np.zeros((n, 12))
    sy = geo[:, 0] - ys_c
    sz = geo[:, 1] - zs_c
    yd, zd = geo[:, 2], geo[:, 3]
    v[:, 0] = -sz
    v[:, 1] = -sy
    v[:, 2] = -(sod + depth_off_mm)
    v[:, 3] = zd - sz
    v[:, 4] = yd - sy
    v[:, 5] = sdd - sod - depth_off_mm
    v[:, 6] = px_mm  # u: detector column step, along lab z (ASTRA X)
    v[:, 10] = px_mm  # v: detector row step, along lab y (ASTRA Y)
    return v


def block_extents(shape, vox_mm, z_lo_mm):
    """vol_geom extents (min/max x, y, z in mm) of a block (nz, ny, nx) with voxel size (dz, dy, dx) mm,
    centred laterally on the beam axis and starting at z_lo_mm along the beam."""
    nz, ny, nx = shape
    dz, dy, dx = vox_mm
    return (-nx * dx / 2.0, nx * dx / 2.0, -ny * dy / 2.0, ny * dy / 2.0, z_lo_mm, z_lo_mm + nz * dz)


def make_op(vecs, shape, vox_mm, z_lo_mm, det_n):
    """XrayOperator for a physical-extent block. Needs ASTRA + CUDA."""
    import scipy  # noqa: F401  (before torch)
    import matplotlib  # noqa: F401
    import astra
    from phantom_sim.geometry import XrayOperator

    nz, ny, nx = shape
    ex = block_extents(shape, vox_mm, z_lo_mm)
    vg = astra.create_vol_geom(ny, nx, nz, ex[0], ex[1], ex[2], ex[3], ex[4], ex[5])
    pg = astra.create_proj_geom("cone_vec", det_n, det_n, vecs)
    pid = astra.create_projector("cuda3d", pg, vg, {"VoxelSuperSampling": 1, "DetectorSuperSampling": 1})
    A = XrayOperator(pid)
    assert tuple(A.vol_shape) == (nz, ny, nx), A.vol_shape
    return A


def free_op(A):
    import astra

    astra.projector3d.delete(A.projector_id)


# ---------------------------------------------------------------------------- noise
def apply_noise(p_full, p_1mm, counts0, generator=None):
    """N1: Poisson counts with mean counts0 * exp(-p_1mm); the log-domain noise (-log(c/counts0) - p_1mm)
    is added to the full projection (identical to -log(c/counts0) when p_full = p_1mm)."""
    import torch

    lam = counts0 * torch.exp(-p_1mm)
    c = torch.poisson(lam, generator=generator).clamp_(min=1.0)
    return p_full + (-torch.log(c / counts0) - p_1mm)


# ---------------------------------------------------------------------------- composite operator + CG
def wz_mm(wz_real, dz_mm):
    """Convert a run-2-unit z weight (per-voxel volume units at 2 um) to mu-per-mm units at axial voxel
    dz_mm: equal weight on the physical z-gradient; dz = 2 um gives wz_real * 0.002^2."""
    return float(wz_real) * REF_VOX_MM**4 / dz_mm**2


class VolBlock:
    """Volume unknown (nz, ny, nx) in mu per mm: operator, support and z-penalty. fwd / adj are callables
    (device tensors in, device tensors out); adj includes the adjoint scale."""

    def __init__(self, name, shape, fwd, adj, disc, zvalid, w, face_known, device):
        import torch

        self.name, self.shape, self.fwd, self.adj, self.w = name, tuple(shape), fwd, adj, float(w)
        self.disc = torch.as_tensor(np.asarray(disc, dtype=np.float32)[None], device=device)  # (1, ny, nx)
        zv = np.asarray(zvalid, dtype=bool)
        self.zmask = torch.as_tensor(zv.astype(np.float32)[:, None, None], device=device)
        idx = np.flatnonzero(zv)
        # z-penalty couples slices zr[0] .. zr[1] - 1 only (no penalty across the rod ends / known faces)
        self.zr = (int(idx[0]), int(idx[-1]) + 1) if face_known and idx.size else None
        self.device = device

    def zeros(self):
        import torch

        return torch.zeros(self.shape, dtype=torch.float32, device=self.device)

    def forward(self, x):
        return self.fwd(x)

    def adjoint(self, r):
        return self.adj(r)

    def mask_(self, v):
        return v.mul_(self.disc).mul_(self.zmask)

    def penalty(self, x):
        if not self.w:
            return None, 0.0
        from phantom_sim.fastrecon import n_diffs, sqtv_grad

        return sqtv_grad(x, (self.w, 0.0, 0.0), n_diffs(self.shape), self.zr)


class ScalarBlock:
    """One scalar unknown s multiplying a fixed projection q."""

    def __init__(self, name, q):
        self.name, self.q, self.device = name, q, q.device
        self.shape = (1,)

    def zeros(self):
        import torch

        return torch.zeros(1, dtype=torch.float32, device=self.device)

    def forward(self, s):
        return self.q * s[0]

    def adjoint(self, r):
        return torch_sum(self.q * r).reshape(1)

    def mask_(self, v):
        return v

    def penalty(self, x):
        return None, 0.0


def torch_sum(t):
    import torch

    return torch.sum(t)


def phys_weight(wz_real, n_slab_diffs, dvol_mm3, dz_mm):
    """Variant d: one physical z-gradient weight for every block. Coefficient on sum(diff^2) is
    wz_real * REF_VOX_MM / n_slab_diffs * dvol / dz^2 (sum of (dmu/dz)^2 dV, scaled so that the 2 um slab
    term equals the run-2 convention wz_real * 0.002^2 * sum(diff^2) / n_slab_diffs exactly)."""
    return float(wz_real) * REF_VOX_MM / float(n_slab_diffs) * dvol_mm3 / dz_mm**2


class Coupling:
    """z-penalty across the boundary between the slab block edge slice (2 um, pooled 4 x 4 to the 8 um outer
    grid and centre-cropped) and the adjacent outer-block slice: c * sum(disc * (S x_s - x_o)^2).
    Fibres are continuous, so the slab and the outer rod must agree at the interface."""

    def __init__(self, i_slab, z_slab, i_out, z_out, pool, crop, disc_o, coef):
        self.i_s, self.z_s, self.i_o, self.z_o = i_slab, z_slab, i_out, z_out
        self.pool, self.disc, self.c = int(pool), disc_o, float(coef)
        self.crop = tuple(int(v) for v in crop)  # (lo, hi) pooled pixels removed on each side

    def _S(self, xs):
        import torch.nn.functional as F

        v = F.avg_pool2d(xs[self.z_s][None, None], self.pool)[0, 0]
        lo, hi = self.crop
        return v[lo:v.shape[0] - hi, lo:v.shape[1] - hi]

    def _ST(self, d, shape_s):
        import torch.nn.functional as F

        lo, hi = self.crop
        v = F.pad(d, (lo, hi, lo, hi))
        return v.repeat_interleave(self.pool, 0).repeat_interleave(self.pool, 1) / float(self.pool**2)

    def grads(self, xs):
        """Returns ((i_s, z_s, g_s_slice), (i_o, z_o, g_o_slice), value)."""
        d = (self._S(xs[self.i_s]) - xs[self.i_o][self.z_o]) * self.disc
        val = self.c * float((d * d).sum())
        g = 2.0 * self.c * d
        return (self.i_s, self.z_s, self._ST(g, xs[self.i_s].shape)), (self.i_o, self.z_o, -g), val


def solve_cg_blocks(blocks, b, n_iter, tol=1e-4, min_it=3, log=None, couplings=()):
    """CG on the normal equations of mean((sum_k A_k x_k - b)^2) + sum_k penalty_k(x_k), unknowns restricted
    to each block's support. Stops when the objective changed by < tol (relative) over the last 10
    iterations (cap n_iter). Returns (list of solutions, info dict)."""
    import torch

    M = float(b.numel())
    hist = {"iter": [], "data_loss": [], "pen": [], "obj": []}
    objs = []
    stop_rule, stop_it = "cap", n_iter - 1
    with torch.no_grad():
        xs = [blk.zeros() for blk in blocks]
        s = b.clone()  # residual b - A x, x0 = 0
        r = [blk.mask_(blk.adjoint(s).mul_(2.0 / M)) for blk in blocks]
        p = [v.clone() for v in r]
        rs = sum(float(torch.sum(v * v)) for v in r)
        for it in range(n_iter):
            Ap = None
            for blk, pk in zip(blocks, p):
                f = blk.forward(pk)
                Ap = f if Ap is None else Ap.add_(f)
                del f
            Hp = []
            for blk, pk in zip(blocks, p):
                h = blk.adjoint(Ap).mul_(2.0 / M)
                g, _ = blk.penalty(pk)
                if g is not None:
                    h.add_(g)
                    del g
                Hp.append(h)
            for cp in couplings:  # quadratic: Hessian-vector product = gradient evaluated at p
                (i_s, z_s, g_s), (i_o, z_o, g_o), _ = cp.grads(p)
                Hp[i_s][z_s].add_(g_s)
                Hp[i_o][z_o].add_(g_o)
            Hp = [blk.mask_(h) for blk, h in zip(blocks, Hp)]
            pHp = sum(float(torch.sum(pk * h)) for pk, h in zip(p, Hp))
            alpha = rs / pHp
            for x, pk, h, rk in zip(xs, p, Hp, r):
                x.add_(pk, alpha=alpha)
                rk.sub_(h, alpha=alpha)
            s.sub_(Ap, alpha=alpha)
            del Ap, Hp
            rs_new = sum(float(torch.sum(v * v)) for v in r)
            for pk, rk in zip(p, r):
                pk.mul_(rs_new / rs).add_(rk)
            rs = rs_new
            dl = float(torch.mean(s * s))
            pl = sum(blk.penalty(x)[1] for blk, x in zip(blocks, xs)) + sum(cp.grads(xs)[2] for cp in couplings)
            obj = dl + pl
            objs.append(obj)
            for k, v in (("iter", it), ("data_loss", dl), ("pen", pl), ("obj", obj)):
                hist[k].append(float(v))
            if log:
                log(f"it {it} data {dl:.4g} pen {pl:.4g} obj {obj:.6g}")
            if it >= min_it and len(objs) > 10 and abs(objs[-11] - objs[-1]) / max(abs(objs[-1]), 1e-30) < tol:
                stop_rule, stop_it = "obj_plateau", it
                break
            if rs <= 0.0:
                stop_rule, stop_it = "zero_residual", it
                break
    return xs, {"stop_rule": stop_rule, "stop_it": stop_it, "history": hist}


def calibrate_adjoint(A, seed=0):
    """Scale c with <A x, y> = c <x, A^T y> on smooth positive x, y = A x': makes the composite normal
    equations consistent whatever normalisation ASTRA's backprojector uses for physical voxels."""
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)
    shape = tuple(A.vol_shape)
    x = 1.0 + 0.2 * torch.rand(shape, generator=gen, device="cuda")
    x2 = 1.0 + 0.2 * torch.rand(shape, generator=gen, device="cuda")
    y = A(x2)
    del x2
    num = float(torch.sum(A(x) * y))
    den = float(torch.sum(x * A.T(y)))
    return num / den


# ---------------------------------------------------------------------------- metrics
def disc_mask(n, pix_um, r_um):
    c0 = (n - 1) / 2.0
    p = (np.arange(n) - c0) * pix_um
    return (p[:, None] ** 2 + p[None, :] ** 2) <= r_um**2


def core_stats(core):
    """Otsu fibre / resin split, CNR, void-like fraction (definitions of recon261008.py)."""
    core = np.asarray(core, dtype=np.float64).ravel()
    hist, edges = np.histogram(core, bins=400, range=tuple(np.percentile(core, [0.1, 99.9])))
    c = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    thr = c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]
    fib, res = core[core > thr], core[core <= thr]
    if fib.size == 0 or res.size == 0:
        return {"otsu": float(thr), "fibre_fraction": float(fib.size / core.size), "fibre_mean": None,
                "resin_mean": None, "resin_std": None, "cnr": None, "void_like_fraction": None}
    return {"otsu": float(thr), "fibre_fraction": float(fib.size / core.size), "fibre_mean": float(fib.mean()),
            "resin_mean": float(res.mean()), "resin_std": float(res.std()),
            "cnr": float((fib.mean() - res.mean()) / res.std()),
            "void_like_fraction": float(np.mean(core < 0.5 * float(res.mean()))) if res.mean() > 0 else None}


def crop_to_gt(rec, gt_shape):
    """Centre-crop the recon slab block to the GT slab grid (same voxel pitch, both centred on 0)."""
    d = [(rs - gs) // 2 for rs, gs in zip(rec.shape, gt_shape)]
    return rec[d[0]:d[0] + gt_shape[0], d[1]:d[1] + gt_shape[1], d[2]:d[2] + gt_shape[2]]


def slab_metrics(rec_slab, gt, cfg):
    """Corr with GT, CNR, Otsu fibre fraction, void-like fraction in the slab core (z in [-0.4, 0.4] mm,
    inside the rod disc), recon block cropped to the GT slab grid."""
    rc = crop_to_gt(rec_slab, gt.shape)
    zc = slab_z_um(cfg) / 1000.0
    core = (np.abs(zc) <= CORE_HALF_MM)[:, None, None] & disc_mask(gt.shape[1], cfg.vox_um, cfg.rod_r_um)[None]
    a, g = rc[core].astype(np.float64), gt[core].astype(np.float64)
    corr = float(np.corrcoef(a, g)[0, 1])
    st = core_stats(a)
    st["corr"] = corr
    return st, core_stats(g), rc


# ---------------------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="run directory (summary.json, slices.npz, recon_slab.npy)")
    p.add_argument("--cache", default=None, help="GT cache dir (.npy keyed by rod length and seed)")
    p.add_argument("--length-mm", type=float, default=5.0)
    p.add_argument("--variant", choices=["a", "b", "c", "d", "control"], default="a",
                   help="d = b with one physical z weight for all blocks plus coupling across the block boundaries")
    p.add_argument("--noise", choices=["N0", "N1"], default="N0")
    p.add_argument("--wz-real", type=float, default=2e7, help="slab z weight, run-2 units")
    p.add_argument("--wz-outer-real", type=float, default=2e7, help="outer block z weight, run-2 units")
    p.add_argument("--n-iter", type=int, default=None, help="cap (default 300; 5 with --smoke)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="tiny rod (R 60 um), 3 x 3 grid, det 32, few iterations")
    return p


def build_recon_blocks(args, cfg, vecs, fib_len_mm, device, bp_calib=True):
    """Recon blocks for the chosen variant. Returns (blocks, ops_to_free, info)."""
    import torch

    L = fib_len_mm
    vox = cfg.vox_um / 1000.0
    nzs, nys, nxs = cfg.rec_slab_shape
    ops, info = [], {}
    zc = (np.arange(nzs) + 0.5) * vox - nzs * vox / 2.0
    control = args.variant == "control"
    zvalid = (np.abs(zc) <= SLAB_HALF_MM + 1e-9) if control else np.ones(nzs, bool)
    A = make_op(vecs, cfg.rec_slab_shape, (vox, vox, vox), -nzs * vox / 2.0, cfg.det_n)
    ops.append(A)
    c = calibrate_adjoint(A) if bp_calib else 1.0
    info["adjoint_ratio_slab"] = c
    disc = disc_mask(nxs, cfg.vox_um, cfg.rod_r_um + cfg.pad_vox * cfg.vox_um)
    slab = VolBlock("slab", cfg.rec_slab_shape, A.__call__, lambda r, A=A, c=c: A.T(r).mul_(c), disc, zvalid,
                    wz_mm(args.wz_real, vox), control, device)
    blocks = [slab]
    couplings = []
    n_slab_diffs = (nzs - 1) * nys * nxs
    if args.variant in ("b", "c", "d"):
        dzo = cfg.rec_outer_dz_um / 1000.0
        lat = cfg.rec_outer_lat_um / 1000.0
        n_lat = cfg.rec_outer_n_lat
        z_in = nzs * vox / 2.0
        n_out = int(math.ceil((L / 2.0 - z_in) / dzo - 1e-9))
        if n_out < 1:
            raise SystemExit("rod too short for outer blocks")
        shape_o = (n_out, n_lat, n_lat)
        disc_o = disc_mask(n_lat, cfg.rec_outer_lat_um, cfg.rod_r_um + cfg.pad_vox * cfg.rec_outer_lat_um)
        qsum = None
        for side in (-1, +1):
            z_lo = z_in if side > 0 else -z_in - n_out * dzo
            zcen = z_lo + (np.arange(n_out) + 0.5) * dzo
            zv = np.abs(zcen) <= L / 2.0 + 1e-9
            Ao = make_op(vecs, shape_o, (dzo, lat, lat), z_lo, cfg.det_n)
            ops.append(Ao)
            if args.variant in ("b", "d"):
                co = calibrate_adjoint(Ao) if bp_calib else 1.0
                info[f"adjoint_ratio_outer{side:+d}"] = co
                if args.variant == "b":
                    w_o = wz_mm(args.wz_outer_real, dzo)
                else:  # physical weight; sqtv_grad divides by the block's own number of differences
                    w_o = phys_weight(args.wz_outer_real, n_slab_diffs, dzo * lat * lat, dzo) * (n_out - 1) * n_lat * n_lat
                blocks.append(VolBlock(f"outer{side:+d}", shape_o, Ao.__call__,
                                       lambda r, Ao=Ao, co=co: Ao.T(r).mul_(co), disc_o, zv,
                                       w_o, True, device))
                if args.variant == "d":
                    pool = int(round(lat / vox))
                    extra = nxs // pool - n_lat
                    crop = (extra // 2, extra - extra // 2)
                    assert nxs % pool == 0 and extra >= 0, (nxs, pool, n_lat)
                    dz_c = 0.5 * (vox + dzo)
                    coef = phys_weight(args.wz_outer_real, n_slab_diffs, lat * lat * dz_c, dz_c)
                    disc_t = torch.as_tensor(disc_o.astype(np.float32), device=device)
                    z_s, z_o = (nzs - 1, 0) if side > 0 else (0, n_out - 1)
                    couplings.append(Coupling(0, z_s, len(blocks) - 1, z_o, pool, crop, disc_t, coef))
                    info[f"coupling{side:+d}"] = {"coef": coef, "w_outer": w_o, "pool": pool, "crop": crop}
            else:
                mu_mean = FVF * MU_GLASS + (1.0 - FVF) * MU_RESIN
                u = torch.as_tensor((mu_mean * disc_o[None] * zv[:, None, None]).astype(np.float32), device=device)
                q = Ao(u)
                qsum = q if qsum is None else qsum.add_(q)
                del u, q
        if args.variant == "c":
            blocks.append(ScalarBlock("uniform_outer", qsum))
        info["n_outer_slices"] = n_out
    return blocks, ops, info, couplings


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = Cfg.smoke() if a.smoke else Cfg()
    L = a.length_mm
    if (a.variant == "control") != (abs(L - 1.0) < 1e-9):
        raise SystemExit("variant control goes with --length-mm 1 (and only then)")
    n_iter = a.n_iter if a.n_iter is not None else (5 if a.smoke else 300)
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.basename(os.path.normpath(a.out))

    def log(msg):
        print(f"[{tag}] {msg}", flush=True)

    # ground truth (cached) ---------------------------------------------------------------------
    cache = a.cache if not a.smoke else (os.path.join(a.cache, "smoke") if a.cache else None)
    fib = load_fibres(L, a.seed, cfg, cache)
    gt = gt_slab(fib, L, a.seed, cfg, cache)
    t_gt = time.time() - t0
    log(f"GT slab {gt.shape} ready in {t_gt:.0f} s, {fib.radii.size} fibres")

    import scipy  # noqa: F401  (before torch)
    import matplotlib  # noqa: F401

    matplotlib.use("Agg")
    import torch

    dev = "cuda"
    geo = synth_motors(cfg.grid_n, cfg.pitch_mm, MAG, cfg.tile_n, cfg.tile_off_mm)
    vecs = cone_vectors_mm(geo, SDD_MM, MAG, cfg.px_mm)
    vox = cfg.vox_um / 1000.0

    # forward projection --------------------------------------------------------------------------
    t1 = time.time()
    nz_gt, ny_gt, nx_gt = gt.shape
    A = make_op(vecs, gt.shape, (vox, vox, vox), -SLAB_HALF_MM, cfg.det_n)
    g = torch.as_tensor(gt, device=dev)
    p_1mm = A(g)
    del g
    free_op(A)
    p = p_1mm.clone()
    if L > 1.0 + 1e-9:
        dzo = cfg.outer_dz_um / 1000.0
        for side in (-1, +1):
            go = gt_outer(fib, L, a.seed, cfg, cache, side)
            z_lo = SLAB_HALF_MM if side > 0 else -L / 2.0
            Ao = make_op(vecs, go.shape, (dzo, vox, vox), z_lo, cfg.det_n)
            t = torch.as_tensor(go, device=dev)
            p.add_(Ao(t))
            del t, go
            free_op(Ao)
    if a.noise == "N1":
        gen = torch.Generator(device=dev).manual_seed(a.seed + 1)
        b = apply_noise(p, p_1mm, COUNTS0, gen)
    else:
        b = p
    del p_1mm
    if b is not p:
        del p
    t_fwd = time.time() - t1
    log(f"forward {tuple(b.shape)} in {t_fwd:.0f} s, data range {float(b.min()):.3g} .. {float(b.max()):.3g}")

    # reconstruction --------------------------------------------------------------------------------
    t2 = time.time()
    blocks, ops, binfo, couplings = build_recon_blocks(a, cfg, vecs, L, dev)
    log(f"blocks {[blk.name for blk in blocks]} {binfo}")
    xs, sinfo = solve_cg_blocks(blocks, b, n_iter, tol=1e-4, log=log, couplings=couplings)
    t_solve = time.time() - t2
    rec = xs[0].cpu().numpy()
    scalar = float(xs[-1][0]) if a.variant == "c" else None
    log(f"solved: stop {sinfo['stop_rule']} at it {sinfo['stop_it']} in {t_solve:.0f} s")

    # outputs ---------------------------------------------------------------------------------------
    st, gst, rc = slab_metrics(rec, gt, cfg)
    ny, nx = rc.shape[1:]
    zm = rc.shape[0] // 2
    np.savez_compressed(os.path.join(a.out, "slices.npz"),
                        rec_xy=rc[zm], rec_xz=rc[:, ny // 2, :], rec_yz=rc[:, :, nx // 2],
                        gt_xy=gt[zm], gt_xz=gt[:, ny // 2, :], gt_yz=gt[:, :, nx // 2])
    np.save(os.path.join(a.out, "recon_slab.npy"), rec.astype(np.float16))
    summ = {"args": vars(a), "cfg": cfg.__dict__, "n_iter_cap": n_iter, "metrics": st, "gt_stats": gst,
            "stop_rule": sinfo["stop_rule"], "stop_it": sinfo["stop_it"], "scalar_outer": scalar,
            "wz_slab_mm": blocks[0].w, "block_info": binfo, "gt_s": t_gt, "forward_s": t_fwd, "solve_s": t_solve,
            "total_s": time.time() - t0, "history": sinfo["history"]}
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1, default=float)
    log(f"done: corr {st['corr']:.4f} cnr {st['cnr']} fibre_fraction {st['fibre_fraction']:.3f} "
        f"void_like {st['void_like_fraction']}")
    for A_ in ops:
        free_op(A_)


if __name__ == "__main__":
    main()
