"""CLI: TILED (stitched) plenoptic acquisition of a carbon-fibre / epoxy phantom (exp10, CFRP feasibility).

Question: with the source-detector distance fixed, carbon fibres (~7 um, low absorption contrast)
need a higher magnification, so the sample no longer fits one detector image. Option 2: M ~ 22
(2.5 um pixel at the sample, 640 um field of view on the 256 x 256 Timepix) and a 2 x 2 grid of
lateral sample positions (tiles) covering a 1 mm diameter sample, reconstructed JOINTLY (all tiles'
projections in one cone_vec geometry, no image-domain stitching).

Phantom: fibres wander independently on momentum-driven waypoint paths (same model as
run_plenoptic_waypoint), UNIFORM waviness over the whole sample (no calm/wavy split), non-overlap
kept by re-packing. The dense O(N^2) re-pack of the waypoint driver does not scale to ~10^4 fibres,
so this driver uses a cell-list neighbour search (pure numpy, no scipy).

Attenuation is physical (per um, converted per voxel) and the projections carry Poisson noise at
`i0` counts per pixel (0 = clean). Reconstruction is done in units of mu_fibre (projections divided
by mu_fibre per voxel), so fibre = 1, matrix = mu_matrix / mu_fibre, air = 0, and the solver's lr
and TV weight keep the meaning they have in the other drivers.

Module-level code is stdlib + numpy only; `main` defers every torch/astra/CUDA import.

Usage (cluster, CUDA interpreter):
    python -m phantom_sim.run_plenoptic_tiled --out phantom_sim_results/exp10_tiled/set1 \
        --step-um 0.25 --recon 0:0.5 --recon 12500:0.5
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from phantom_sim.run_plenoptic_waypoint import _catmull_rom, realized_angle_p90


# ----------------------------------------------------------------------------- packing (numpy)
def neighbor_pairs(p, cutoff):
    """All index pairs (i < j) whose centre distance is < cutoff, via a uniform cell list. p (2,N)."""
    x, y = p[0], p[1]
    n = x.size
    cx = np.floor((x - x.min()) / cutoff).astype(np.int64)
    cy = np.floor((y - y.min()) / cutoff).astype(np.int64)
    ncy = int(cy.max()) + 3
    key = (cx + 1) * ncy + (cy + 1)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    I, J = [], []
    for dx, dy in ((0, 0), (1, -1), (1, 0), (1, 1), (0, 1)):  # half stencil: each cell pair once
        tk = key + dx * ncy + dy
        lo = np.searchsorted(ks, tk, side="left")
        cnt = np.searchsorted(ks, tk, side="right") - lo
        tot = int(cnt.sum())
        if tot == 0:
            continue
        i = np.repeat(np.arange(n), cnt)
        offs = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        j = order[np.repeat(lo, cnt) + offs]
        if dx == 0 and dy == 0:
            keep = j > i
            i, j = i[keep], j[keep]
        I.append(i)
        J.append(j)
    if not I:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    i = np.concatenate(I)
    j = np.concatenate(J)
    d2 = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2
    keep = d2 < cutoff * cutoff
    return i[keep], j[keep]


def relax_move_pairs(p, radii, R, tol, iters=250):
    """Neighbour-list version of run_plenoptic_waypoint.relax_move (same update rule): push
    overlapping pairs apart and keep every fibre surface inside the rope of radius R."""
    p = np.array(p, dtype=np.float64, copy=True)
    n = p.shape[1]
    lim = R - radii
    cutoff = 2.0 * float(radii.max())
    for _ in range(iters):
        rad = np.hypot(p[0], p[1])
        over = np.clip(rad - lim, 0.0, None)
        if float(over.max()) > 1e-9:
            p = p - over * (p / (rad + 1e-9))
        i, j = neighbor_pairs(p, cutoff)
        dx = p[0, i] - p[0, j]
        dy = p[1, i] - p[1, j]
        dist = np.hypot(dx, dy)
        pen = np.clip(radii[i] + radii[j] - dist - tol, 0.0, None)
        if (pen.size == 0 or float(pen.max()) <= 1e-3) and float(over.max()) <= 1e-9:
            break
        f = 0.6 * pen / (dist + 1e-9)
        p[0] += np.bincount(i, f * dx, n) - np.bincount(j, f * dx, n)
        p[1] += np.bincount(i, f * dy, n) - np.bincount(j, f * dy, n)
    return p


def worst_overlap_pairs(p, radii):
    i, j = neighbor_pairs(p, 2.0 * float(radii.max()))
    if i.size == 0:
        return 0.0
    dist = np.hypot(p[0, i] - p[0, j], p[1, i] - p[1, j])
    return float(np.clip(radii[i] + radii[j] - dist, 0.0, None).max())


def pack_cross_section(
    R, fvf, d_mean, d_std, d_min, d_max, seed, tol, shake_rounds=30, shake_um=0.5
):
    """Random non-overlapping cross-section at fibre volume fraction ~fvf in a rope of radius R.
    Hex lattice at the target number density -> jitter -> re-pack -> `shake_rounds` of random
    kicks + re-pack to erase the lattice order. Returns (centres (2,N) um, radii (N,) um)."""
    rng = np.random.default_rng(int(seed))
    r_max = d_max / 2.0
    er2 = (d_mean / 2.0) ** 2 + (d_std / 2.0) ** 2  # E[r^2]
    n = int(round(fvf * R * R / er2))
    radii = np.clip(rng.normal(d_mean / 2.0, d_std / 2.0, n), d_min / 2.0, d_max / 2.0)
    Rin = R - r_max
    a = math.sqrt(2.0 * math.pi * Rin * Rin / (math.sqrt(3.0) * n)) * 0.99
    m = int(math.ceil(Rin / a)) + 2
    ii, jj = np.meshgrid(np.arange(-m, m + 1), np.arange(-2 * m, 2 * m + 1), indexing="ij")
    px = (ii + 0.5 * (jj % 2)) * a
    py = jj * a * math.sqrt(3.0) / 2.0
    rr = np.hypot(px, py).ravel()
    pick = np.argsort(rr)[:n]
    p = np.stack([px.ravel()[pick], py.ravel()[pick]])
    if p.shape[1] < n:
        raise RuntimeError("hex lattice too sparse for the requested fvf")
    p = p + 0.25 * a * rng.standard_normal(p.shape)
    p = relax_move_pairs(p, radii, R, tol)
    for _ in range(int(shake_rounds)):
        p = relax_move_pairs(p + shake_um * rng.standard_normal(p.shape), radii, R, tol, 100)
    return p, radii


def wander_uniform(base, radii, depth, R, step, K, revert=0.14, persistence=0.74, tol=0.05, seed=0):
    """Uniform-severity version of run_plenoptic_waypoint.waypoint_wander_config (same momentum
    wander, neighbour-list re-pack). Returns cfg (depth,2,N) um."""
    rng = np.random.default_rng(int(seed))
    base = np.asarray(base, float)
    N = base.shape[1]
    ctrl = np.empty((K, 2, N))
    ctrl[0] = relax_move_pairs(base, radii, R, tol)
    p = ctrl[0].copy()
    vel = np.zeros((2, N))
    for k in range(1, K):
        vel = persistence * vel + step * rng.standard_normal((2, N))
        p_prev = p
        p = relax_move_pairs(p + vel - revert * (p - base), radii, R, tol)
        vel = p - p_prev
        ctrl[k] = p
    cfg = _catmull_rom(ctrl, depth)
    for z in range(depth):
        if worst_overlap_pairs(cfg[z], radii) > tol:
            cfg[z] = relax_move_pairs(cfg[z], radii, R, tol, iters=120)
    return cfg


def angle_stats(cfg, voxel_um):
    """Local fibre deviation angle from the axis (deg), per fibre and slice."""
    sl = np.gradient(cfg, voxel_um, axis=0)
    ang = np.degrees(np.arctan(np.hypot(sl[:, 0, :], sl[:, 1, :])))
    p90 = realized_angle_p90(cfg, voxel_um)
    return {
        "local_mean_deg": float(ang.mean()),
        "local_p90_deg": float(np.percentile(ang, 90)),
        "local_p99_deg": float(np.percentile(ang, 99)),
        "local_max_deg": float(ang.max()),
        "per_fibre_p90_mean_deg": float(p90.mean()),
    }


# ----------------------------------------------------------------------------- geometry (numpy)
def tile_offsets_um(n_tiles_side, step_um):
    """Centred n x n grid of lateral sample offsets (x, y) in um."""
    c = (np.arange(n_tiles_side) - (n_tiles_side - 1) / 2.0) * step_um
    return [(float(ox), float(oy)) for oy in c for ox in c]


def plenoptic_ranges_um(half_angle_deg, sdd_um, magnification):
    """Source / detector grid half-ranges that keep the focal point in the volume
    (det = source * (M - 1)) and give the requested maximum ray half-angle
    atan((source + det) / sdd)."""
    src = math.tan(math.radians(half_angle_deg)) * sdd_um / magnification
    return src, src * (magnification - 1.0)


def coverage_map(shape_yx, voxel_um, offsets_um, fov_half_um):
    """Number of tiles whose focal-plane field of view covers each transverse voxel."""
    ny, nx = shape_yx
    y = (np.arange(ny) - (ny - 1) / 2.0) * voxel_um
    x = (np.arange(nx) - (nx - 1) / 2.0) * voxel_um
    X, Y = np.meshgrid(x, y)
    cov = np.zeros((ny, nx), np.int32)
    for ox, oy in offsets_um:
        cov += (np.abs(X - ox) <= fov_half_um) & (np.abs(Y - oy) <= fov_half_um)
    return cov


def pearson(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def parse_recon(spec):
    i0, tv = spec.split(":")
    return float(i0), float(tv)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--smoke", action="store_true", help="Tiny fast problem (still needs CUDA).")
    p.add_argument("--recon", action="append", type=parse_recon, default=None,
                   help="I0:TV pair, repeatable. I0 = counts per pixel per position (0 = clean).")
    # Sample / phantom
    p.add_argument("--sample-radius-um", type=float, default=500.0, help="1 mm diameter rod.")
    p.add_argument("--fvf", type=float, default=0.55)
    p.add_argument("--diam-mean-um", type=float, default=7.0)
    p.add_argument("--diam-std-um", type=float, default=0.3)
    p.add_argument("--diam-min-um", type=float, default=6.0)
    p.add_argument("--diam-max-um", type=float, default=8.0)
    p.add_argument("--pack-seed", type=int, default=0)
    p.add_argument("--step-um", type=float, default=0.25,
                   help="Per-waypoint wander kick (um), uniform over the sample (waviness knob).")
    p.add_argument("--waypoint-spacing-um", type=float, default=15.0)
    p.add_argument("--persistence", type=float, default=0.74)
    p.add_argument("--revert", type=float, default=0.14)
    p.add_argument("--overlap-tol-um", type=float, default=0.05)
    p.add_argument("--wave-seed", type=int, default=0)
    p.add_argument("--nz", type=int, default=204, help="Depth slices (204 x 2.5 um = 510 um).")
    p.add_argument("--voxel-um", type=float, default=2.5)
    # Attenuation (12 keV estimates: carbon fibre rho 1.78, epoxy rho 1.20)
    p.add_argument("--mu-fibre-per-um", type=float, default=2.60e-4)
    p.add_argument("--mu-matrix-per-um", type=float, default=2.10e-4)
    p.add_argument("--noise-seed", type=int, default=0)
    # Propagation-based phase contrast + Paganin retrieval (off by default = absorption only)
    p.add_argument("--phase", action="store_true")
    p.add_argument("--energy-kev", type=float, default=12.0)
    p.add_argument("--delta-fibre", type=float, default=2.56e-6, help="CF rho 1.78 at 12 keV.")
    p.add_argument("--delta-matrix", type=float, default=1.85e-6, help="Epoxy rho 1.20 at 12 keV.")
    p.add_argument("--phase-fine", type=int, default=4, help="Detector oversampling for the propagation.")
    p.add_argument("--source-fwhm-um", type=float, default=2.0, help="Source spot FWHM (blur at the sample).")
    p.add_argument("--paganin-ratio-um", type=float, default=None,
                   help="delta/mu for Paganin (default: fibre-matrix difference ratio).")
    # Geometry
    p.add_argument("--sdd-mm", type=float, default=1171.57)
    p.add_argument("--magnification", type=float, default=22.0)
    p.add_argument("--half-angle-deg", type=float, default=9.66, help="Max ray half-angle of the array setup.")
    p.add_argument("--detector-pixel-um", type=float, default=55.0)
    p.add_argument("--detector-px", type=int, default=256)
    p.add_argument("--n-grid", type=int, default=21)
    p.add_argument("--n-tiles-side", type=int, default=2)
    p.add_argument("--tile-step-um", type=float, default=540.0)
    p.add_argument("--super-sampling", type=int, default=2)
    p.add_argument("--solver", choices=["adam", "cgls", "fista"], default="adam",
                   help="adam = original loop; cgls / fista = GPU solvers in phantom_sim.reconstruct "
                        "(cgls ignores the TV weight; n_iter is its stopping rule).")
    p.add_argument("--recon-super-sampling", type=int, default=None,
                   help="Projector super-sampling for the RECONSTRUCTION only (data keep "
                        "--super-sampling). Default: same as --super-sampling.")
    p.add_argument("--pad-transverse-vox", type=int, default=8)
    p.add_argument("--pad-depth-vox", type=int, default=8)
    # Solver
    p.add_argument("--n-iter", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--log-every", type=int, default=10)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    recons = args.recon or [(0.0, 0.5)]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    vox = args.voxel_um
    if args.smoke:
        R, nz, n_grid, n_iter, log_every = 60.0, 16, 3, 4, 1
        tile_step = 40.0
        det_px = 32
    else:
        R, nz, n_grid, n_iter, log_every = (args.sample_radius_um, args.nz, args.n_grid,
                                            args.n_iter, args.log_every)
        tile_step = args.tile_step_um
        det_px = args.detector_px

    # 1. Phantom (host side).
    print(f"Packing cross-section: R={R} um, fvf={args.fvf}, d=N({args.diam_mean_um},{args.diam_std_um}) um ...",
          flush=True)
    base, radii = pack_cross_section(R, args.fvf, args.diam_mean_um, args.diam_std_um, args.diam_min_um,
                                     args.diam_max_um, args.pack_seed, args.overlap_tol_um)
    K = max(4, int(round(nz * vox / args.waypoint_spacing_um)) + 1)
    print(f"  {radii.size} fibres; wander K={K}, step={args.step_um} um ...", flush=True)
    cfg = wander_uniform(base, radii, nz, R, args.step_um, K, revert=args.revert,
                         persistence=args.persistence, tol=args.overlap_tol_um, seed=args.wave_seed)
    ang = angle_stats(cfg, vox)
    worst = max(worst_overlap_pairs(cfg[z], radii) for z in range(nz))
    fvf_eff = float(np.sum(radii ** 2) / R ** 2)
    print(f"  angles {json.dumps({k: round(v, 2) for k, v in ang.items()})}; worst overlap {worst:.3f} um; "
          f"fvf {fvf_eff:.3f}", flush=True)
    np.savez(out_dir / "phantom_gt.npz", cfg=cfg.astype(np.float32), radii=radii, base=base)

    from phantom_sim.phantom import voxelize_config
    import torch
    from phantom_sim.geometry import (build_plenoptic_geometry, make_plenoptic_projector, plenoptic_grid,
                                      XrayOperator, delete_projector)
    from phantom_sim.reconstruct import reconstruct, reconstruct_cgls, reconstruct_fista

    n_tr = int(math.ceil(2.0 * R / vox)) + 2
    mu_f = args.mu_fibre_per_um * vox
    mu_m = args.mu_matrix_per_um * vox
    obj = voxelize_config(cfg, radii, (n_tr, n_tr), voxel_um=vox, axis=0, mu_fibre=mu_f, mu_matrix=mu_m,
                          supersample=4)
    yy = (np.arange(n_tr) - (n_tr - 1) / 2.0) * vox
    disc = np.hypot(yy[None, :], yy[:, None]) <= R
    obj *= disc[None]  # epoxy rod, air outside
    gt_norm = obj / mu_f  # fibre 1, matrix mu_m/mu_f, air 0
    fibre_core = gt_norm > 0.999
    matrix_only = disc[None] & (np.abs(gt_norm - mu_m / mu_f) < 1e-6)

    # 2. Geometry: n x n tiles, each a full plenoptic grid with the sample shifted laterally.
    sdd_um = args.sdd_mm * 1000.0
    sod_um = sdd_um / args.magnification
    src_r, det_r = plenoptic_ranges_um(args.half_angle_deg, sdd_um, args.magnification)
    offsets = tile_offsets_um(args.n_tiles_side, tile_step)
    pix_sample = args.detector_pixel_um / args.magnification
    fov_half = 0.5 * det_px * pix_sample
    print(f"Geometry: SOD {sod_um / 1000:.2f} mm, SDD {args.sdd_mm} mm, M {args.magnification}, pixel at sample "
          f"{pix_sample:.2f} um, FOV {2 * fov_half:.0f} um; source +/-{src_r / 1000:.2f} mm, detector "
          f"+/-{det_r / 1000:.1f} mm; {len(offsets)} tiles at {offsets}", flush=True)
    src0, det0 = plenoptic_grid(src_r / vox, det_r / vox, n=n_grid)

    def tiled_geometry(det_pixel_um):
        vecs = []
        for ox, oy in offsets:  # moving the sample by +o == moving source and detector by -o
            sh = np.array([[ox / vox], [oy / vox]])
            vecs.append(build_plenoptic_geometry(src0 - sh, det0 - sh, sod_um / vox, sdd_um / vox,
                                                 det_pixel_um / vox, det_pixel_um / vox))
        return np.vstack(vecs)

    geom = tiled_geometry(args.detector_pixel_um)
    pad_t, pad_d = args.pad_transverse_vox, args.pad_depth_vox
    padded_shape = (nz + 2 * pad_d, n_tr + 2 * pad_t, n_tr + 2 * pad_t)
    obj_sl = (slice(pad_d, pad_d + nz), slice(pad_t, pad_t + n_tr), slice(pad_t, pad_t + n_tr))
    pid, _ = make_plenoptic_projector(padded_shape, geom, sinogram_size=[det_px, det_px, geom.shape[0]],
                                      super_sampling=args.super_sampling)
    A = XrayOperator(pid)
    vol_phys = np.pad(obj, ((pad_d, pad_d), (pad_t, pad_t), (pad_t, pad_t)))
    with torch.no_grad():
        absorb = A(torch.tensor(vol_phys, device="cuda")).detach()
    print(f"  projections {tuple(absorb.shape)}, absorbance max {float(absorb.max()):.4f}, "
          f"mean {float(absorb.mean()):.4f}", flush=True)

    trans = None
    if args.phase:
        # Propagation-based phase contrast: exit wave from projected mu and delta on a `fine`-times finer
        # detector grid, Fresnel propagation over z_eff in sample-plane coordinates (Fresnel scaling
        # theorem), Gaussian source blur, binning to the real pixels. The recon later sees Paganin-retrieved
        # data (two-material, delta/mu ratio of fibre vs matrix).
        import torch.nn.functional as F

        fine = args.phase_fine
        lam_um = 12.398e-4 / args.energy_kev
        z_eff = sod_um * (sdd_um - sod_um) / sdd_um
        dx = pix_sample / fine
        pid_f, _ = make_plenoptic_projector(padded_shape, tiled_geometry(args.detector_pixel_um / fine),
                                            sinogram_size=[det_px * fine, det_px * fine, geom.shape[0]],
                                            super_sampling=1)
        Af = XrayOperator(pid_f)
        vol_delta = voxelize_config(cfg, radii, (n_tr, n_tr), voxel_um=vox, axis=0,
                                    mu_fibre=args.delta_fibre * vox, mu_matrix=args.delta_matrix * vox,
                                    supersample=4) * disc[None]
        with torch.no_grad():
            Pb = Af(torch.tensor(vol_phys, device="cuda"))  # absorbance
            Pd = Af(torch.tensor(np.pad(vol_delta, ((pad_d, pad_d), (pad_t, pad_t), (pad_t, pad_t))),
                                 device="cuda"))  # projected delta, um
        delete_projector(pid_f)
        del Af, vol_delta
        nf = det_px * fine
        padf = 16 * fine
        fq = torch.fft.fftfreq(nf + 2 * padf, d=dx, device="cuda")
        f2 = fq[:, None] ** 2 + fq[None, :] ** 2
        prop = torch.exp(-1j * math.pi * lam_um * z_eff * f2)
        sig = args.source_fwhm_um / 2.3548
        blur = torch.exp(-2.0 * math.pi ** 2 * sig ** 2 * f2)
        trans = torch.empty_like(absorb)
        nproj = geom.shape[0]
        with torch.no_grad():
            for k0 in range(0, nproj, 32):
                k1 = min(nproj, k0 + 32)
                b = Pb[:, k0:k1, :].permute(1, 0, 2).unsqueeze(1)
                d = Pd[:, k0:k1, :].permute(1, 0, 2).unsqueeze(1)
                b = F.pad(b, (padf,) * 4, mode="replicate")[:, 0]
                d = F.pad(d, (padf,) * 4, mode="replicate")[:, 0]
                psi = torch.exp(-0.5 * b) * torch.exp(-1j * (2.0 * math.pi / lam_um) * d)
                inten = torch.fft.ifft2(torch.fft.fft2(psi) * prop).abs() ** 2
                inten = torch.fft.ifft2(torch.fft.fft2(inten) * blur).real
                inten = inten[:, padf:padf + nf, padf:padf + nf]
                inten = inten.reshape(k1 - k0, det_px, fine, det_px, fine).mean(dim=(2, 4))
                trans[:, k0:k1, :] = inten.permute(1, 0, 2)
        del Pb, Pd
        torch.cuda.empty_cache()
        ratio = args.paganin_ratio_um or ((args.delta_fibre - args.delta_matrix)
                                          / (args.mu_fibre_per_um - args.mu_matrix_per_um))
        padc = 128
        fqc = torch.fft.fftfreq(det_px + 2 * padc, d=pix_sample, device="cuda")
        pag = 1.0 / (1.0 + 4.0 * math.pi ** 2 * z_eff * ratio * (fqc[:, None] ** 2 + fqc[None, :] ** 2))
        print(f"  phase: lambda {lam_um * 1e4:.3f} A, z_eff {z_eff / 1000:.2f} mm, Fresnel length "
              f"{math.sqrt(lam_um * z_eff):.2f} um, source FWHM {args.source_fwhm_um} um, Paganin ratio "
              f"{ratio:.4g} um; transmission range {float(trans.min()):.4f}..{float(trans.max()):.4f}",
              flush=True)

        def paganin_absorbance(t):
            out = torch.empty_like(t)
            for k0 in range(0, t.shape[1], 64):
                k1 = min(t.shape[1], k0 + 64)
                x = t[:, k0:k1, :].permute(1, 0, 2).unsqueeze(1)
                x = F.pad(x, (padc,) * 4, mode="replicate")[:, 0]
                x = torch.fft.ifft2(torch.fft.fft2(x) * pag).real[:, padc:padc + det_px, padc:padc + det_px]
                out[:, k0:k1, :] = (-torch.log(torch.clamp(x, min=1e-6))).permute(1, 0, 2)
            return out

    # Reconstruction operator: same geometry, optionally a different (cheaper) super-sampling, so
    # the data stay generated with the --super-sampling projector (no inverse crime).
    A_rec = A
    rss = args.recon_super_sampling
    if rss is not None and rss != args.super_sampling:
        pid_rec, _ = make_plenoptic_projector(padded_shape, geom, sinogram_size=[det_px, det_px, geom.shape[0]],
                                              super_sampling=rss)
        A_rec = XrayOperator(pid_rec)

    cov = coverage_map((n_tr, n_tr), vox, offsets, fov_half)
    np.save(out_dir / "coverage.npy", cov.astype(np.uint8))
    gt_pad = np.pad(gt_norm, ((pad_d, pad_d), (pad_t, pad_t), (pad_t, pad_t)))
    disc3 = np.broadcast_to(disc[None], gt_norm.shape)

    def corr_metric(x_pad):
        return pearson(x_pad[obj_sl][disc3], gt_norm[disc3])

    zc, yc = nz // 2, n_tr // 2
    summary = []
    for i0, tv in recons:
        tag = ("pag_" if args.phase else "") + f"i0_{i0:g}_tv{tv:g}"
        if args.solver != "adam":
            tag += f"_{args.solver}_ss{rss or args.super_sampling}"
        print(f"=== recon {tag} ===", flush=True)
        if args.phase:
            if i0 > 0:
                gen = torch.Generator(device="cuda").manual_seed(int(args.noise_seed))
                t = torch.poisson(i0 * trans, generator=gen) / i0
            else:
                t = trans
            proj = paganin_absorbance(t) / mu_f
            del t
        elif i0 > 0:
            gen = torch.Generator(device="cuda").manual_seed(int(args.noise_seed))
            counts = torch.poisson(i0 * torch.exp(-absorb), generator=gen)
            proj = -torch.log(torch.clamp(counts, min=1.0) / i0) / mu_f
            del counts
        else:
            proj = absorb / mu_f
        if args.solver == "cgls":
            recon, hist = reconstruct_cgls(A_rec, proj, n_iter=n_iter, log_every=log_every, gt=gt_pad,
                                           metric_fn=corr_metric)
        elif args.solver == "fista":
            recon, hist = reconstruct_fista(A_rec, proj, n_iter=n_iter, tv_weights=(tv, 0.0, 0.0),
                                            lower_clamp=0.0, log_every=log_every, gt=gt_pad,
                                            metric_fn=corr_metric)
        else:
            recon, hist = reconstruct(A_rec, proj, mask=None, n_iter=n_iter, lr=args.lr,
                                      tv_weights=(tv, 0.0, 0.0), log_every=log_every, gt=gt_pad,
                                      lower_clamp=0.0, plateau_scheduler=True, metric_fn=corr_metric,
                                      early_stop=False)
        print(f"  solver {args.solver}: {hist['time'][-1]:.0f} s; best corr {max(hist['corr']):.4f} at it "
              f"{hist['iter'][int(np.argmax(hist['corr']))]}", flush=True)
        del proj
        torch.cuda.empty_cache()
        r = np.ascontiguousarray(recon[obj_sl])
        mf, mm = float(r[fibre_core].mean()), float(r[matrix_only].mean())
        sm = float(r[matrix_only].std())
        reg = {}
        for c in sorted(set(cov[disc].tolist())):
            m3 = np.broadcast_to((disc & (cov == c))[None], r.shape)
            reg[f"corr_cov{c}"] = pearson(r[m3], gt_norm[m3])
        res = {
            "tag": tag, "i0": i0, "tv_weight": tv,
            "corr_sample": pearson(r[disc3], gt_norm[disc3]), **reg,
            "fibre_mean": mf, "matrix_mean": mm, "matrix_std": sm,
            "cnr": (mf - mm) / sm if sm > 0 else None,
            "gt_contrast": 1.0 - mu_m / mu_f,
            "history": hist,
        }
        sub = out_dir / tag
        sub.mkdir(exist_ok=True)
        np.save(sub / "recon.npy", r.astype(np.float32))
        np.savez(sub / "slices.npz", recon_xy=r[zc], gt_xy=gt_norm[zc], recon_xz=r[:, yc, :],
                 gt_xz=gt_norm[:, yc, :])
        with open(sub / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"  corr(sample)={res['corr_sample']:.4f} {json.dumps({k: round(v, 4) for k, v in reg.items()})} "
              f"CNR={res['cnr']}", flush=True)
        summary.append({k: v for k, v in res.items() if k != "history"})

    delete_projector(A.projector_id)
    if A_rec is not A:
        delete_projector(A_rec.projector_id)
    meta = {
        "smoke": bool(args.smoke), "n_fibres": int(radii.size), "fvf_eff": fvf_eff, "worst_overlap_um": worst,
        "angles": ang, "diam_realized_mean_um": float(2 * radii.mean()),
        "diam_realized_std_um": float(2 * radii.std()), "K": K, "sample_radius_um": R, "nz": nz,
        "n_transverse": n_tr, "voxel_um": vox, "mu_fibre_per_um": args.mu_fibre_per_um,
        "mu_matrix_per_um": args.mu_matrix_per_um, "sod_mm": sod_um / 1000.0, "sdd_mm": args.sdd_mm,
        "magnification": args.magnification, "pixel_at_sample_um": pix_sample, "fov_um": 2 * fov_half,
        "half_angle_deg": args.half_angle_deg, "source_range_um": src_r, "det_range_um": det_r,
        "n_grid": n_grid, "tiles_um": offsets, "n_projections": int(geom.shape[0]),
        "n_iter": n_iter, "lr": args.lr, "step_um": args.step_um, "args": vars(args) | {"recon": recons},
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "runs": summary}, f, indent=2)
    print(f"Saved {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
