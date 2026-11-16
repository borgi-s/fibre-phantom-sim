"""CLI: continuous-exposure MOTION BLUR in a simultaneous plenoptic array (exp14).

In a simultaneous multi-source array the workpiece moves along the beam axis (= fibre axis = array
dim 0) at constant speed v during an exposure t. Projection is linear, so the time-integrated
projection equals the projection of the object box-blurred along dim 0 over L = v * t, centred on the
mid-exposure position. So: build a phantom LONGER along dim 0 by the largest L, box-blur it along dim 0,
crop the central nz slices, forward-project, reconstruct with the standard static model. The reference
ground truth is the UNBLURRED central crop (mid-exposure position); the blurred crop (what the data
actually contains) is also scored.

Phantom, geometry and recon recipe are those of run_plenoptic_waypoint (wavy half = localised defect).
The waypoint config and voxelisation run ONCE at the extended depth; the projector is built once and
the speed ladder is looped, writing motion_metrics.json after every rung.

Module-level code is stdlib + numpy only; `main` defers every torch/astra/CUDA import to its body.

Usage (cluster, CUDA interpreter):
    python -m phantom_sim.run_plenoptic_motion --out phantom_sim_results/exp14_motion/a08 --step-wavy 0.85
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from phantom_sim.run_plenoptic_tilt import max_plenoptic_half_angle_deg
from phantom_sim.run_plenoptic_local import (
    wavy_half_mask,
    region_corr,
)
from phantom_sim.run_plenoptic_waypoint import (
    waypoint_wander_config,
    draw_radii,
    realized_angle_p90,
    worst_overlap,
)


def exposure_length_um(speed_m_per_min, exposure_ms):
    """Travel distance (um) during one exposure: v [m/min] -> um/s (x 1e6/60) times t [s]."""
    return float(speed_m_per_min) * 1e6 / 60.0 * (float(exposure_ms) * 1e-3)


def box_blur_axis0(vol, length_vox):
    """Centred moving average along axis 0 over a FRACTIONAL length (voxels).

    Exact for a piecewise-constant voxel profile: the cumulative sum is linearly interpolated at the
    fractional window edges, so total mass is preserved (away from the volume ends) and a constant
    volume stays constant (the window is clipped to the volume and normalised by its clipped width).
    length <= 1 returns an unchanged copy. Output has the input shape (float64 for length > 1).
    """
    vol = np.asarray(vol)
    L = float(length_vox)
    if L <= 1.0:
        return vol.copy()
    n = vol.shape[0]
    C = np.zeros((n + 1,) + vol.shape[1:], dtype=np.float64)
    np.cumsum(vol, axis=0, dtype=np.float64, out=C[1:])
    centre = np.arange(n) + 0.5  # voxel i spans [i, i+1]
    lo = np.clip(centre - L / 2.0, 0.0, float(n))
    hi = np.clip(centre + L / 2.0, 0.0, float(n))

    def cum_at(b):
        k = np.minimum(np.floor(b).astype(np.int64), n - 1)
        f = (b - k).reshape((n,) + (1,) * (vol.ndim - 1))
        return C[k] + f * (C[k + 1] - C[k])

    width = (hi - lo).reshape((n,) + (1,) * (vol.ndim - 1))
    return (cum_at(hi) - cum_at(lo)) / width


def gauss_blur_yx(vol, sigma_vox):
    """Separable Gaussian blur along axes 1 and 2 (transverse y, x); axis 0 is untouched.

    Rigid transverse vibration during an exposure = convolution of the object with the displacement
    distribution (linearity), here an isotropic Gaussian of std sigma. Kernel truncated at 4 sigma and
    normalised to sum 1; zero padding at the borders (the object sits inside a padded frame).
    sigma <= 0 returns an unchanged copy. Output dtype is float32 or wider (input dtype promoted).
    """
    vol = np.asarray(vol)
    sigma = float(sigma_vox)
    if sigma <= 0.0:
        return vol.copy()
    r = int(math.ceil(4.0 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    dt = np.result_type(vol.dtype, np.float32)
    out = vol.astype(dt, copy=True)
    for axis in (1, 2):
        n = out.shape[axis]
        src = out
        out = np.zeros_like(src)
        for j, w in enumerate(k):
            d = j - r  # out[i] += w * src[i + d]
            if abs(d) >= n:
                continue
            dst_sl = [slice(None)] * 3
            src_sl = [slice(None)] * 3
            dst_sl[axis] = slice(max(0, -d), n - max(0, d))
            src_sl[axis] = slice(max(0, d), n - max(0, -d))
            out[tuple(dst_sl)] += dt.type(w) * src[tuple(src_sl)]
        del src
    return out


def crop_center_axis0(vol, nz):
    """Central nz slices along axis 0 (extended depth minus nz must be even for an exact centre)."""
    n = vol.shape[0]
    start = (n - nz) // 2
    return vol[start : start + nz]


def extended_depth(nz, lmax_vox):
    return int(nz + 2 * math.ceil(lmax_vox / 2.0) + 2)


def parse_speeds(s):
    return [float(x) for x in str(s).split(",") if x.strip() != ""]


def parse_sigmas(s):
    return [float(x) for x in str(s).split(",") if x.strip() != ""]


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--out", required=True, help="Output directory for recons + masks + truth."
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny fast problem (still needs CUDA to recon); L scaled to fit.",
    )
    # Motion
    p.add_argument(
        "--exposure-ms",
        type=float,
        default=15.0,
        help="Exposure time (ms); 15 ms = 3 s dose point at 200x flux.",
    )
    p.add_argument(
        "--speeds-m-per-min",
        type=str,
        default="0,0.1,0.4,0.65,1.0",
        help="Comma list of workpiece speeds (m/min) along the fibre axis; 0 = static reference.",
    )
    # Transverse jitter (replaces the speed ladder when --jitter-sigmas-um is non-empty)
    p.add_argument(
        "--jitter-sigmas-um",
        type=str,
        default="",
        help="Comma list of isotropic Gaussian transverse vibration std (um). Non-empty = run a "
        "JITTER ladder (fixed speed, see below) instead of the speed ladder.",
    )
    p.add_argument(
        "--jitter-speed-m-per-min",
        type=float,
        default=0.0,
        help="Fixed axial speed (m/min) for the jitter ladder (uses --exposure-ms).",
    )
    # Waypoint wander
    p.add_argument(
        "--step-calm",
        type=float,
        default=0.35,
        help="Per-waypoint kick (um) in the calm half.",
    )
    p.add_argument(
        "--step-wavy",
        type=float,
        default=0.85,
        help="Per-waypoint kick (um) in the wavy half (0.85 = the a08 rung; 0.35 = control).",
    )
    p.add_argument(
        "--waypoint-spacing-um",
        type=float,
        default=15.0,
        help="z spacing between wander waypoints (10-20 um). K = depth/spacing + 1.",
    )
    p.add_argument("--persistence", type=float, default=0.74)
    p.add_argument("--revert", type=float, default=0.14)
    p.add_argument("--overlap-tol-um", type=float, default=0.05)
    p.add_argument("--x-center-um", type=float, default=0.0)
    p.add_argument("--transition-um", type=float, default=100.0)
    p.add_argument(
        "--wave-seed",
        type=int,
        default=0,
        help="Seed for the wander (keep fixed across a ladder).",
    )
    # Polydisperse diameters
    p.add_argument("--diam-mean-um", type=float, default=12.0)
    p.add_argument("--diam-std-um", type=float, default=2.0)
    p.add_argument("--diam-min-um", type=float, default=9.0)
    p.add_argument("--diam-max-um", type=float, default=15.0)
    p.add_argument("--diam-seed", type=int, default=3)
    # Phantom / geometry / recon (mirrors run_plenoptic_waypoint)
    p.add_argument("--nz", type=int, default=256)
    p.add_argument("--ny", type=int, default=256)
    p.add_argument("--nx", type=int, default=256)
    p.add_argument("--domain-radius-um", type=float, default=215.0)
    p.add_argument("--fvf", type=float, default=0.4)
    p.add_argument("--r-mean-um", type=float, default=6.0)
    p.add_argument("--voxel-um", type=float, default=2.0)
    p.add_argument("--mu-fibre", type=float, default=1.0)
    p.add_argument("--mu-matrix", type=float, default=0.0)
    p.add_argument("--pack-iters", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sod-mm", type=float, default=129.24)
    p.add_argument("--sdd-mm", type=float, default=1171.57)
    p.add_argument("--detector-pixel-um", type=float, default=55.0)
    p.add_argument("--source-range-um", type=float, default=22000.0)
    p.add_argument("--det-range-um", type=float, default=177400.0)
    p.add_argument("--n-grid", type=int, default=21)
    p.add_argument("--super-sampling", type=int, default=2)
    p.add_argument("--pad-transverse-vox", type=int, default=64)
    p.add_argument("--pad-depth-vox", type=int, default=32)
    p.add_argument("--n-iter", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--tv-weight", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=10)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.smoke:
        nz, ny, nx = 16, 64, 64
        n_grid, n_iter, log_every, pad_t, pad_d, pack_iters, domain_radius = (
            3,
            6,
            1,
            8,
            2,
            10,
            55.0,
        )
    else:
        nz, ny, nx = args.nz, args.ny, args.nx
        n_grid, n_iter, log_every = args.n_grid, args.n_iter, args.log_every
        pad_t, pad_d, pack_iters, domain_radius = (
            args.pad_transverse_vox,
            args.pad_depth_vox,
            args.pack_iters,
            args.domain_radius_um,
        )
    voxel_um = args.voxel_um
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Speed ladder -> blur lengths. Smoke: scale so the largest L is nz/2 voxels.
    speeds = parse_speeds(args.speeds_m_per_min)
    jitter_sigmas = parse_sigmas(args.jitter_sigmas_um)
    jitter = len(jitter_sigmas) > 0
    if jitter:
        # one rung per sigma, all at the fixed axial speed
        speeds = [float(args.jitter_speed_m_per_min)] * len(jitter_sigmas)
    L_um_list = [exposure_length_um(v, args.exposure_ms) for v in speeds]
    L_scale = 1.0
    if args.smoke and max(L_um_list) > 0:
        cap_um = (nz / 2.0) * voxel_um
        if max(L_um_list) > cap_um:
            L_scale = cap_um / max(L_um_list)
            L_um_list = [x * L_scale for x in L_um_list]
    L_vox_list = [x / voxel_um for x in L_um_list]
    nz_ext = extended_depth(nz, max(L_vox_list))
    off = (nz_ext - nz) // 2
    print(
        f"Exposure {args.exposure_ms} ms; speeds {speeds} m/min -> L = "
        f"{[round(x, 2) for x in L_um_list]} um ({[round(x, 2) for x in L_vox_list]} vox)"
        + (f" [smoke scale {L_scale:.4f}]" if L_scale != 1.0 else "")
        + f"; nz_ext={nz_ext}"
    )

    from phantom_sim.phantom import pack_bundle, voxelize_config
    import torch
    from phantom_sim.geometry import (
        build_plenoptic_geometry,
        make_plenoptic_projector,
        plenoptic_grid,
        XrayOperator,
        delete_projector,
    )
    from phantom_sim.reconstruct import reconstruct
    from phantom_sim.metrics import (
        psnr,
        ssim,
        register,
        resolution_along_across,
        corr_with_gt,
    )

    # 1. Straight cross-section for the fibre positions; per-fibre diameters.
    print(f"Packing straight cross-section (fvf={args.fvf}, r={args.r_mean_um} um) ...")
    cfg0, _ = pack_bundle(
        domain_radius_um=domain_radius,
        fvf=args.fvf,
        r_mean_um=args.r_mean_um,
        r_sigma_um=0.0,
        n_slices=2,
        misalignment="none",
        iters=pack_iters,
        seed=args.seed,
    )
    base_centers = cfg0[0]
    n_fibres = int(base_centers.shape[1])
    radii = draw_radii(
        n_fibres,
        args.diam_mean_um,
        args.diam_std_um,
        args.diam_min_um,
        args.diam_max_um,
        args.diam_seed,
    )

    # 2. Waypoint wander at the EXTENDED depth (once).
    K = max(4, int(round(nz_ext * voxel_um / args.waypoint_spacing_um)) + 1)
    print(
        f"Waypoint wander: {n_fibres} fibres, K={K} waypoints, step_wavy={args.step_wavy} ..."
    )
    cfg = waypoint_wander_config(
        base_centers,
        radii,
        nz_ext,
        domain_radius,
        voxel_um,
        args.step_calm,
        args.step_wavy,
        K,
        x_center_um=args.x_center_um,
        transition_um=args.transition_um,
        revert=args.revert,
        persistence=args.persistence,
        tol=args.overlap_tol_um,
        seed=args.wave_seed,
    )
    ang = realized_angle_p90(cfg, voxel_um)
    bad = wavy_half_mask(base_centers, x_center_um=args.x_center_um)
    n_bad = int(bad.sum())
    worst = max(worst_overlap(cfg[z], radii) for z in range(nz_ext))
    fvf_eff = float(np.sum(radii**2) / domain_radius**2)
    print(
        f"  wavy-half angle p90 mean={np.mean(ang[bad]):.1f} deg, calm={np.mean(ang[~bad]):.1f} deg; "
        f"worst overlap {worst:.3f} um; fvf {fvf_eff:.3f}"
    )

    # 3. Geometry.
    detector_z = (args.sdd_mm * 1000.0) / voxel_um
    pixel_size = args.detector_pixel_um / voxel_um
    src, det = plenoptic_grid(
        args.source_range_um / voxel_um, args.det_range_um / voxel_um, n=n_grid
    )
    num_imgs = n_grid * n_grid
    vol_z0 = (args.sod_mm * 1000.0) / voxel_um
    padded_shape = (nz + 2 * pad_d, ny + 2 * pad_t, nx + 2 * pad_t)
    obj_sl = (
        slice(pad_d, pad_d + nz),
        slice(pad_t, pad_t + ny),
        slice(pad_t, pad_t + nx),
    )
    sinogram_size = [padded_shape[1], padded_shape[2], num_imgs]
    max_half_angle = max_plenoptic_half_angle_deg(
        args.source_range_um, args.det_range_um, args.sdd_mm * 1000.0
    )
    print(f"  plenoptic max ray half-angle = {max_half_angle:.2f} deg")

    # 4. Voxelize the EXTENDED object and the wavy-half fibres (bad mask from the central crop).
    obj_ext = voxelize_config(
        cfg,
        radii,
        (ny, nx),
        voxel_um=voxel_um,
        axis=0,
        mu_fibre=args.mu_fibre,
        mu_matrix=args.mu_matrix,
        supersample=4,
    )
    gt_static = np.ascontiguousarray(crop_center_axis0(obj_ext, nz))
    if n_bad > 0:
        bad_ext = voxelize_config(
            cfg[:, :, bad],
            radii[bad],
            (ny, nx),
            voxel_um=voxel_um,
            axis=0,
            mu_fibre=1.0,
            mu_matrix=0.0,
            supersample=4,
        )
        bad_mask = np.ascontiguousarray(
            crop_center_axis0(bad_ext, nz) > (0.5 * args.mu_fibre)
        )
    else:
        bad_mask = np.zeros_like(gt_static, dtype=bool)
    good_mask = (gt_static > (0.5 * args.mu_fibre)) & (~bad_mask)

    np.save(out_dir / "gt_static.npy", gt_static.astype(np.float32))
    np.save(out_dir / "bad_mask.npy", bad_mask.astype(np.uint8))
    np.savez(
        out_dir / "wave_gt.npz",
        cfg=cfg.astype(np.float32),
        radii=radii,
        base_x=base_centers[0],
        base_y=base_centers[1],
        bad=bad,
        angle_p90_deg=ang,
        nz_ext=nz_ext,
    )

    # 5. Projector once.
    geom = build_plenoptic_geometry(
        src, det, vol_z0, detector_z, pixel_size, pixel_size
    )
    pid, _ = make_plenoptic_projector(
        padded_shape,
        geom,
        sinogram_size=sinogram_size,
        super_sampling=args.super_sampling,
    )
    A = XrayOperator(pid)

    meta = {
        "smoke": bool(args.smoke),
        "model": "waypoint+motion_blur",
        "exposure_ms": float(args.exposure_ms),
        "speeds_m_per_min": speeds,
        "smoke_L_scale": float(L_scale),
        "nz_ext": int(nz_ext),
        "step_calm": float(args.step_calm),
        "step_wavy": float(args.step_wavy),
        "waypoint_spacing_um": float(args.waypoint_spacing_um),
        "n_waypoints": int(K),
        "persistence": float(args.persistence),
        "revert": float(args.revert),
        "overlap_tol_um": float(args.overlap_tol_um),
        "worst_overlap_um": float(worst),
        "x_center_um": float(args.x_center_um),
        "transition_um": float(args.transition_um),
        "wave_seed": int(args.wave_seed),
        "diam_mean_um": float(args.diam_mean_um),
        "diam_std_um": float(args.diam_std_um),
        "diam_realized_mean_um": float(2 * radii.mean()),
        "diam_realized_std_um": float(2 * radii.std()),
        "diam_seed": int(args.diam_seed),
        "fvf_eff": fvf_eff,
        "max_half_angle_deg": float(max_half_angle),
        "n_fibres": int(n_fibres),
        "n_bad": int(n_bad),
        "nz": nz,
        "ny": ny,
        "nx": nx,
        "voxel_um": args.voxel_um,
        "domain_radius_um": args.domain_radius_um,
        "fvf": args.fvf,
        "r_mean_um": args.r_mean_um,
        "mu_fibre": args.mu_fibre,
        "mu_matrix": args.mu_matrix,
        "seed": args.seed,
        "sod_mm": args.sod_mm,
        "sdd_mm": args.sdd_mm,
        "detector_pixel_um": args.detector_pixel_um,
        "source_range_um": args.source_range_um,
        "det_range_um": args.det_range_um,
        "n_grid": args.n_grid,
        "n_iter": n_iter,
        "lr": args.lr,
        "tv_weight": args.tv_weight,
        "pad_transverse_vox": pad_t,
        "pad_depth_vox": pad_d,
        "peak_deg_wavy_mean": float(np.mean(ang[bad])) if n_bad else None,
        "peak_deg_calm_mean": float(np.mean(ang[~bad])) if (n_fibres - n_bad) else None,
    }
    if jitter:
        meta["model"] = "waypoint+motion_blur+transverse_jitter"
        meta["jitter_sigmas_um"] = jitter_sigmas
        meta["jitter_speed_m_per_min"] = float(args.jitter_speed_m_per_min)
    metrics_name = "jitter_metrics.json" if jitter else "motion_metrics.json"
    results = []

    def write_json():
        with open(out_dir / metrics_name, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "results": results}, f, indent=2)

    # 6. Speed ladder (or jitter ladder at a fixed speed).
    sig_um_list = jitter_sigmas if jitter else [0.0] * len(speeds)
    for v, L_um, L_vox, sig_um in zip(speeds, L_um_list, L_vox_list, sig_um_list):
        sig_vox = sig_um / voxel_um
        blurred_ext = box_blur_axis0(obj_ext, L_vox)
        gt_blur = np.ascontiguousarray(crop_center_axis0(blurred_ext, nz)).astype(
            gt_static.dtype
        )
        del blurred_ext
        if jitter:
            # transverse blur commutes with the axis-0 crop, so blur the (smaller) crop
            gt_blur = gauss_blur_yx(gt_blur, sig_vox).astype(gt_static.dtype)
        gt_blur_vs_static = float(corr_with_gt(gt_blur, gt_static))

        vol = np.pad(gt_blur, ((pad_d, pad_d), (pad_t, pad_t), (pad_t, pad_t)))
        volt = torch.tensor(vol, device="cuda")
        proj = A(volt).detach()
        del volt
        torch.cuda.empty_cache()

        def corr_metric(recon_padded_np, _gt=gt_static):
            return corr_with_gt(np.ascontiguousarray(recon_padded_np[obj_sl]), _gt)

        recon, _ = reconstruct(
            A,
            proj,
            mask=None,
            n_iter=n_iter,
            lr=args.lr,
            tv_weights=(args.tv_weight, 0.0, 0.0),
            x_init=None,
            log_every=log_every,
            gt=vol,
            target_psnr=None,
            lower_clamp=0.0,
            plateau_scheduler=True,
            metric_fn=corr_metric,
            early_stop=False,
        )
        recon_obj = np.ascontiguousarray(recon[obj_sl])
        del proj, recon, vol
        torch.cuda.empty_cache()

        c_all = float(corr_with_gt(recon_obj, gt_static))
        c_all_blur = float(corr_with_gt(recon_obj, gt_blur))
        c_bad = region_corr(recon_obj, gt_static, bad_mask)
        c_good = region_corr(recon_obj, gt_static, good_mask)
        res = resolution_along_across(register(recon_obj, gt_static), fibre_axis=0)
        try:
            ssim_val = float(ssim(recon_obj, gt_static))
        except Exception as e:  # skimage may be broken in some cluster envs
            print(f"  (ssim unavailable, saving null: {e})")
            ssim_val = None

        vdir = out_dir / (f"j{sig_um:g}" if jitter else f"v{v:g}")
        vdir.mkdir(parents=True, exist_ok=True)
        np.save(vdir / "recon.npy", recon_obj.astype(np.float32))
        jit_fields = (
            {"jitter_sigma_um": float(sig_um), "jitter_sigma_vox": float(sig_vox)}
            if jitter
            else {}
        )
        results.append(
            {
                **jit_fields,
                "speed_m_per_min": float(v),
                "L_um": float(L_um),
                "L_vox": float(L_vox),
                "corr_all": c_all,
                "corr_all_vs_blurred_gt": c_all_blur,
                "corr_wavy_region": c_bad,
                "corr_calm_region": c_good,
                "corr_gt_blurred_vs_static": gt_blur_vs_static,
                "psnr": float(psnr(recon_obj, gt_static)),
                "ssim": ssim_val,
                "resolution": res,
            }
        )
        write_json()
        print(
            f"  v={v:g} m/min sigma={sig_um:g} um L={L_um:.1f} um ({L_vox:.1f} vox): corr={c_all:.4f} "
            f"corr(vs blurred GT)={c_all_blur:.4f} wavy={c_bad} calm={c_good} "
            f"GT-blur-vs-static={gt_blur_vs_static:.4f}"
        )

    delete_projector(A.projector_id)
    del A
    torch.cuda.empty_cache()
    write_json()
    print(f"Saved {out_dir / metrics_name}")


if __name__ == "__main__":
    main()
