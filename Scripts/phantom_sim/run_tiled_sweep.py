"""exp11: fast-solver / regularisation / stopping-rule sweep on the exp10b carbon-fibre tiled problem.

The phantom and the clean super-sampling-2 projections are built ONCE (identical to exp10b t1:
SDD 1171.57 mm, M 22, 2 x 2 tiles, step 0.33 um) and cached; every job then loads the cache, adds
Poisson noise with the exp10b seed and runs a list of solver configs (JSON) at recon
super-sampling 1. Per config it writes metrics.json (one entry per stopping rule, see
fastrecon.Monitor) and slices.npz (xy mid-depth + xz per rule). Resumable: configs whose
metrics.json exists are skipped.

Config keys: name, solver (fista | cg | adam), i0 (0 = clean), w [wz, wy, wx], huber [w_h, eps] or
null, lower (0), upper (null), n_iter, lr (adam), restart (fista), ss (recon super-sampling, 1),
init {"from": <name>, "rule": <rule>} (warm start from an earlier config in the same file),
stop_when_done (stop once all GT-free rules fired; default true except adam).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import matplotlib  # before torch: DTU HPC conda envs hit CXXABI_1.3.15 otherwise

matplotlib.use("Agg")

from phantom_sim import run_plenoptic_tiled as T


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--configs", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--noise-seed", type=int, default=0)
    p.add_argument("--only", nargs="*", default=None, help="Run only these config names.")
    p.add_argument("--problem", choices=["cf_tiled", "glass260703"], default="cf_tiled")
    p.add_argument("--make-phase", default=None, help="glass: build trans_phase_<TAG>.npy (polychromatic) and exit")
    p.add_argument("--phase-spectrum", default=None, help="npz with E (keV) and 'behind' (counts per bin)")
    p.add_argument("--al-mm", type=float, default=0.5, help="Al filter applied to the measured spectrum")
    p.add_argument("--src-fwhm-um", type=float, default=6.2, help="source blur FWHM in the sample plane")
    p.add_argument("--e-min", type=float, default=8.0)
    p.add_argument("--e-max", type=float, default=70.0)
    p.add_argument("--e-step", type=float, default=2.0)
    return p


AL_E = np.array([3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 50, 60, 80, 100, 150.])  # NIST XCOM, Al, cm2/g
AL_MU = np.array([788, 360.5, 193.4, 115.3, 50.33, 26.23, 7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018,
                  0.1704, 0.1378])


def make_phase_poly(cache, tag, spec_npz, al_mm, src_fwhm_um, e_min, e_max, e_step):
    """Polychromatic propagation-based phase contrast for the cached glass phantom.

    Spectrum: the measured 260529 spectrum behind the cube ('behind', counts per ~1 keV bin), filtered by al_mm of
    Al (the 260703 runs used a thin Al sheet), re-binned to e_step keV between e_min and e_max. Per energy: exit wave
    exp(-B/2) exp(-i k D(E)) with delta(E) = delta(16 keV) (16/E)^2 and the (effective, energy-independent) recon
    absorbance B; Fresnel propagation over z_eff; intensities summed with the spectral weights; Gaussian source blur
    (src_fwhm_um in the sample plane); 4x finer detector binned to 256. Writes trans_phase_<tag>.npy + meta json.
    """
    import torch
    import torch.nn.functional as F
    import phantom_sim.run_plenoptic_dose as d
    from phantom_sim.geometry import XrayOperator, delete_projector
    vox, n, nz_vol, nz = 2.0, 650, 800, 500
    mu_f, mu_m = 1.4e-3, 3.5e-4
    yy = (np.arange(n) - (n - 1) / 2.0) * vox
    sq = (np.abs(yy)[None, :] <= 500.0) & (np.abs(yy)[:, None] <= 500.0)
    pc = np.load(cache / "phantom_cfg.npz")
    cfg, radii = pc["cfg"], pc["radii"]
    sp = np.load(spec_npz)
    E1, w1 = sp["E"].astype(float), np.clip(sp["behind"].astype(float), 0, None)
    mu_al = np.exp(np.interp(np.log(np.clip(E1, 3, 150)), np.log(AL_E), np.log(AL_MU))) * 2.699
    w1 = w1 * np.exp(-mu_al * al_mm / 10.0)
    edges = np.arange(e_min, e_max + e_step, e_step)
    Ek, wk = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (E1 >= a) & (E1 < b)
        if w1[sel].sum() > 0:
            Ek.append(float(np.sum(E1[sel] * w1[sel]) / w1[sel].sum()))
            wk.append(float(w1[sel].sum()))
    wk = np.array(wk) / np.sum(wk)
    e_mean = float(np.sum(np.array(Ek) * wk))
    print(f"phase {tag}: {len(Ek)} energies {Ek[0]:.1f}..{Ek[-1]:.1f} keV, weighted mean {e_mean:.1f} keV, Al {al_mm} mm, "
          f"source blur {src_fwhm_um} um", flush=True)
    delta16_f, delta16_m = 2.1e-6, 1.04e-6
    sod_um, sdd_um = 129240.0, 1171570.0
    z_eff = sod_um * (sdd_um - sod_um) / sdd_um
    fine = 4
    pix_sample = 55.0 / (sdd_um / sod_um)
    src_r = d.SOURCE_RANGE_MM_FIXED * 1e3 / d.recon_pixel_size
    det_r = d.DET_RANGE_MM_FIXED * 1e3 / d.recon_pixel_size
    gN = d.GRID_N
    src = np.meshgrid(np.linspace(-src_r, src_r, gN), np.linspace(src_r, -src_r, gN), indexing="ij")
    src = np.flip(np.stack([c.flatten() for c in src], axis=0), 0)
    det = np.meshgrid(np.linspace(det_r, -det_r, gN), np.linspace(-det_r, det_r, gN), indexing="ij")
    det = np.flip(np.stack([c.flatten() for c in det], axis=0), 0)
    pidf, _ = d.setup_astra_plenoptic(
        vol_recon_size=d.CT_vol_size, src_vu_pix=src, det_vu_pix=det,
        vol_z0_pix=d.z_voxels_downscale * 12.924e4 / d.recon_pixel_size + d.z_pos_offset,
        detector_z=d.z_voxels_downscale * 117.157e4 / d.recon_pixel_size - d.z_pos_offset,
        pixel_size_x=d.pixel_size_x / fine, pixel_size_y=d.pixel_size_y / fine,
        sinogram_size=[256 * fine, 256 * fine, det.shape[-1]], super_sampling=1, vol_z_offset_pix=d.vol_z_offset_pix)
    Af = XrayOperator(pidf)
    vol = torch.zeros((nz_vol, n, n), device="cuda")
    with torch.no_grad():
        vol[:nz] = voxelize_gpu(cfg, radii, n, vox, mu_f, mu_m, sq)
        Pb = Af(vol)
        vol.zero_()
        vol[:nz] = voxelize_gpu(cfg, radii, n, vox, delta16_f * vox, delta16_m * vox, sq)  # projected delta(16 keV), um
        Pd = Af(vol)
    delete_projector(pidf)
    del vol
    torch.cuda.empty_cache()
    nf, padf = 256 * fine, 16 * fine
    fq = torch.fft.fftfreq(nf + 2 * padf, d=pix_sample / fine, device="cuda")
    f2 = fq[:, None] ** 2 + fq[None, :] ** 2
    sig = src_fwhm_um / 2.3548
    blur = torch.exp(-2.0 * math.pi ** 2 * sig ** 2 * f2)
    nproj = Pb.shape[1]
    trans = torch.empty((256, nproj, 256), device="cuda")
    with torch.no_grad():
        for k0 in range(0, nproj, 8):
            k1 = min(nproj, k0 + 8)
            bb = F.pad(Pb[:, k0:k1, :].permute(1, 0, 2).unsqueeze(1), (padf,) * 4, mode="replicate")[:, 0]
            dd = F.pad(Pd[:, k0:k1, :].permute(1, 0, 2).unsqueeze(1), (padf,) * 4, mode="replicate")[:, 0]
            amp = torch.exp(-0.5 * bb)
            acc = torch.zeros_like(bb)
            for E, w in zip(Ek, wk):
                lam = 12.398e-4 / E
                phase = (2.0 * math.pi / lam) * dd * (16.0 / E) ** 2
                psi = amp * torch.exp(-1j * phase)
                prop = torch.exp(-1j * math.pi * lam * z_eff * f2)
                acc += float(w) * torch.fft.ifft2(torch.fft.fft2(psi) * prop).abs() ** 2
            inten = torch.fft.ifft2(torch.fft.fft2(acc) * blur).real[:, padf:padf + nf, padf:padf + nf]
            trans[:, k0:k1, :] = inten.reshape(k1 - k0, 256, fine, 256, fine).mean(dim=(2, 4)).permute(1, 0, 2)
    del Pb, Pd
    np.save(cache / f"trans_phase_{tag}.npy", trans.cpu().numpy())
    de = (delta16_f - delta16_m) * (16.0 / e_mean) ** 2
    meta = dict(tag=tag, energies_keV=Ek, weights=wk.tolist(), e_mean_keV=e_mean, al_mm=al_mm, z_eff_um=z_eff,
                pix_sample_um=pix_sample, fine=fine, source_fwhm_um=src_fwhm_um, mu_f_per_vox=mu_f, mu_m_per_vox=mu_m,
                paganin_ratio_um=de / ((mu_f - mu_m) / vox), trans_range=[float(trans.min()), float(trans.max())])
    json.dump(meta, open(cache / f"phase_meta_{tag}.json", "w"), indent=1)
    print(f"  saved trans_phase_{tag}.npy, range {meta['trans_range'][0]:.3f}..{meta['trans_range'][1]:.3f}, "
          f"Paganin ratio {meta['paganin_ratio_um']:.3g} um", flush=True)


def voxelize_gpu(cfg, radii, n, vox, mu_f, mu_m, mask2d):
    """Anti-aliased fibre rasterisation on the GPU: (Z, n, n) per-voxel values.

    cfg (Z, 2, N) fibre centres in um (pixel-centre convention of run_plenoptic_tiled), radii (N,) um.
    Coverage per pixel = clamp(r - d + 0.5 px, 0, 1); fibres do not overlap so a max-scatter is exact.
    """
    import torch
    Z, _, N = cfg.shape
    rp = torch.tensor(radii / vox, device="cuda", dtype=torch.float32)
    h = int(np.ceil(rp.max().item())) + 1
    oy, ox = torch.meshgrid(torch.arange(-h, h + 1, device="cuda"), torch.arange(-h, h + 1, device="cuda"),
                            indexing="ij")
    oy, ox = oy.flatten(), ox.flatten()
    m2 = torch.tensor(mask2d, device="cuda", dtype=torch.float32)
    out = torch.empty((Z, n, n), device="cuda")
    c0 = (n - 1) / 2.0
    for z in range(Z):
        cy = torch.tensor(cfg[z, 0] / vox + c0, device="cuda", dtype=torch.float32)
        cx = torch.tensor(cfg[z, 1] / vox + c0, device="cuda", dtype=torch.float32)
        py = torch.round(cy)[:, None] + oy[None]
        px = torch.round(cx)[:, None] + ox[None]
        d = torch.hypot(py - cy[:, None], px - cx[:, None])
        cov = torch.clamp(rp[:, None] - d + 0.5, 0, 1)
        ok = (py >= 0) & (py < n) & (px >= 0) & (px < n) & (cov > 0)
        flat = torch.zeros(n * n, device="cuda")
        idx = (py[ok] * n + px[ok]).long()
        flat.index_reduce_(0, idx, cov[ok], "amax", include_self=True)
        out[z] = (mu_m + (mu_f - mu_m) * flat.view(n, n)) * m2
    return out


def problem_glass(cache, smoke):
    """Glass fibres (d ~ N(15, 2) um, clipped 11..19) in epoxy, in the REAL 260703 plenoptic geometry.

    Volume (800, 650, 650) at 2 um, axis 0 = beam = fibre axis; the 1 mm cube occupies depth slices 0..499
    (the auto-support on the real data and the CT sample height agree), cross-section a 1000 x 1000 um
    square. Levels per 2 um voxel: fibre 1.4e-3, epoxy 3.5e-4 (the real recons show ~1.0e-3 / ~3.5e-4 with
    ~75% contrast retention). Clean ss-2 absorbance cached, plus the phase-contrast transmission (Fresnel
    propagation over z_eff = SOD (SDD - SOD) / SDD at an effective 16 keV, 4x finer detector, Gaussian source
    blur 4 um FWHM at the sample).
    """
    import torch
    import torch.nn.functional as F
    from phantom_sim.run_real_fastrecon import build_projector
    import phantom_sim.run_plenoptic_dose as d
    from phantom_sim.geometry import XrayOperator, delete_projector
    vox, n, nz_vol, nz = 2.0, 650, 800, 500
    mu_f, mu_m = 1.4e-3, 3.5e-4
    half = 500.0
    yy = (np.arange(n) - (n - 1) / 2.0) * vox
    sq = (np.abs(yy)[None, :] <= half) & (np.abs(yy)[:, None] <= half)
    cov = sq.astype(np.int64)
    cache.mkdir(parents=True, exist_ok=True)
    fgt, fab, ftr = cache / "gt_norm.npy", cache / "absorb.npy", cache / "trans_phase.npy"
    if fgt.exists() and fab.exists():
        gt_norm = np.load(fgt)
        absorb = torch.tensor(np.load(fab), device="cuda")
        print(f"Loaded cache {cache}", flush=True)
    else:
        R = half * np.sqrt(2) + 20
        print("Packing glass phantom ...", flush=True)
        base, radii = T.pack_cross_section(R, 0.55, 15.0, 2.0, 11.0, 19.0, 0, 0.05)
        K = max(4, int(round(nz * vox / 15.0)) + 1)
        cfg = T.wander_uniform(base, radii, nz, R, 0.33, K, revert=0.14, persistence=0.74, tol=0.05, seed=0)
        ang = T.angle_stats(cfg, vox)
        print(f"  {radii.size} fibres, d {2 * radii.mean():.2f} +/- {2 * radii.std():.2f} um; angles "
              f"{json.dumps({k: round(v, 2) for k, v in ang.items()})}", flush=True)
        np.savez(cache / "phantom_cfg.npz", cfg=cfg.astype(np.float32), radii=radii)
        vol = torch.zeros((nz_vol, n, n), device="cuda")
        vol[:nz] = voxelize_gpu(cfg, radii, n, vox, mu_f, mu_m, sq)
        gt_norm = (vol[:nz] / mu_f).cpu().numpy()
        A2 = XrayOperator(build_projector(2))
        with torch.no_grad():
            absorb = A2(vol).detach()
        delete_projector(A2.projector_id)
        np.save(fgt, gt_norm)
        np.save(fab, absorb.cpu().numpy())
        # phase-contrast transmission (same phantom, delta volume), cached once
        lam_um = 12.398e-4 / 16.0
        delta_f, delta_m = 2.1e-6, 1.04e-6  # E-glass rho 2.58, epoxy rho 1.2, at 16 keV
        sod_um, sdd_um = 129240.0, 1171570.0
        z_eff = sod_um * (sdd_um - sod_um) / sdd_um
        fine = 4
        pix_sample = 55.0 / (sdd_um / sod_um)
        src_r = d.SOURCE_RANGE_MM_FIXED * 1e3 / d.recon_pixel_size
        det_r = d.DET_RANGE_MM_FIXED * 1e3 / d.recon_pixel_size
        gN = d.GRID_N
        src = np.meshgrid(np.linspace(-src_r, src_r, gN), np.linspace(src_r, -src_r, gN), indexing="ij")
        src = np.flip(np.stack([c.flatten() for c in src], axis=0), 0)
        det = np.meshgrid(np.linspace(det_r, -det_r, gN), np.linspace(-det_r, det_r, gN), indexing="ij")
        det = np.flip(np.stack([c.flatten() for c in det], axis=0), 0)
        pidf, _ = d.setup_astra_plenoptic(
            vol_recon_size=d.CT_vol_size, src_vu_pix=src, det_vu_pix=det,
            vol_z0_pix=d.z_voxels_downscale * 12.924e4 / d.recon_pixel_size + d.z_pos_offset,
            detector_z=d.z_voxels_downscale * 117.157e4 / d.recon_pixel_size - d.z_pos_offset,
            pixel_size_x=d.pixel_size_x / fine, pixel_size_y=d.pixel_size_y / fine,
            sinogram_size=[256 * fine, 256 * fine, det.shape[-1]], super_sampling=1,
            vol_z_offset_pix=d.vol_z_offset_pix)
        Af = XrayOperator(pidf)
        with torch.no_grad():
            Pb = Af(vol)
            vol.zero_()
            vol[:nz] = voxelize_gpu(cfg, radii, n, vox, delta_f * vox, delta_m * vox, sq)  # projected delta, um
            Pd = Af(vol)
        delete_projector(pidf)
        del vol
        nf, padf = 256 * fine, 16 * fine
        fq = torch.fft.fftfreq(nf + 2 * padf, d=pix_sample / fine, device="cuda")
        f2 = fq[:, None] ** 2 + fq[None, :] ** 2
        prop = torch.exp(-1j * math.pi * lam_um * z_eff * f2)
        sig = 4.0 / 2.3548
        blur = torch.exp(-2.0 * math.pi ** 2 * sig ** 2 * f2)
        nproj = Pb.shape[1]
        trans = torch.empty_like(absorb)
        with torch.no_grad():
            for k0 in range(0, nproj, 16):
                k1 = min(nproj, k0 + 16)
                bb = F.pad(Pb[:, k0:k1, :].permute(1, 0, 2).unsqueeze(1), (padf,) * 4, mode="replicate")[:, 0]
                dd = F.pad(Pd[:, k0:k1, :].permute(1, 0, 2).unsqueeze(1), (padf,) * 4, mode="replicate")[:, 0]
                psi = torch.exp(-0.5 * bb) * torch.exp(-1j * (2.0 * math.pi / lam_um) * dd)
                inten = torch.fft.ifft2(torch.fft.fft2(psi) * prop).abs() ** 2
                inten = torch.fft.ifft2(torch.fft.fft2(inten) * blur).real[:, padf:padf + nf, padf:padf + nf]
                trans[:, k0:k1, :] = inten.reshape(k1 - k0, 256, fine, 256, fine).mean(dim=(2, 4)).permute(1, 0, 2)
        del Pb, Pd
        np.save(ftr, trans.cpu().numpy())
        json.dump(dict(lam_um=lam_um, z_eff_um=z_eff, delta_f=delta_f, delta_m=delta_m, pix_sample_um=pix_sample,
                       fine=fine, source_fwhm_um=4.0, mu_f_per_vox=mu_f, mu_m_per_vox=mu_m,
                       paganin_ratio_um=(delta_f - delta_m) / ((mu_f - mu_m) / vox),
                       trans_range=[float(trans.min()), float(trans.max())]),
                  open(cache / "phase_meta.json", "w"), indent=1)
        print(f"  phase transmission cached, range {float(trans.min()):.3f}..{float(trans.max()):.3f}", flush=True)
        del trans
        torch.cuda.empty_cache()
    obj_sl = (slice(0, nz), slice(0, n), slice(0, n))
    return dict(gt_norm=gt_norm, absorb=absorb, disc=sq, cov=cov, obj_sl=obj_sl, mu_f=mu_f, mu_m=mu_m, nz=nz,
                n_tr=n, make_op=lambda ss: XrayOperator(build_projector(ss)), flat_noise=True, vox=vox,
                phase_file=ftr, cache=cache)


def problem(cache, smoke):
    import torch
    from phantom_sim.geometry import (build_plenoptic_geometry, make_plenoptic_projector, plenoptic_grid,
                                      XrayOperator, delete_projector)
    targs = T.build_parser().parse_args(["--out", str(cache), "--sdd-mm", "1171.57", "--step-um", "0.33"])
    if smoke:
        R, nz, n_grid, tile_step, det_px = 60.0, 16, 3, 40.0, 32
    else:
        R, nz, n_grid, tile_step, det_px = (targs.sample_radius_um, targs.nz, targs.n_grid, targs.tile_step_um,
                                            targs.detector_px)
    vox = targs.voxel_um
    n_tr = int(math.ceil(2.0 * R / vox)) + 2
    mu_f = targs.mu_fibre_per_um * vox
    mu_m = targs.mu_matrix_per_um * vox
    sdd_um = targs.sdd_mm * 1000.0
    sod_um = sdd_um / targs.magnification
    src_r, det_r = T.plenoptic_ranges_um(targs.half_angle_deg, sdd_um, targs.magnification)
    offsets = T.tile_offsets_um(targs.n_tiles_side, tile_step)
    src0, det0 = plenoptic_grid(src_r / vox, det_r / vox, n=n_grid)
    vecs = []
    for ox, oy in offsets:
        sh = np.array([[ox / vox], [oy / vox]])
        vecs.append(build_plenoptic_geometry(src0 - sh, det0 - sh, sod_um / vox, sdd_um / vox,
                                             targs.detector_pixel_um / vox, targs.detector_pixel_um / vox))
    geom = np.vstack(vecs)
    pad_t, pad_d = targs.pad_transverse_vox, targs.pad_depth_vox
    padded = (nz + 2 * pad_d, n_tr + 2 * pad_t, n_tr + 2 * pad_t)
    obj_sl = (slice(pad_d, pad_d + nz), slice(pad_t, pad_t + n_tr), slice(pad_t, pad_t + n_tr))
    yy = (np.arange(n_tr) - (n_tr - 1) / 2.0) * vox
    disc = np.hypot(yy[None, :], yy[:, None]) <= R
    fov_half = 0.5 * det_px * targs.detector_pixel_um / targs.magnification
    cov = T.coverage_map((n_tr, n_tr), vox, offsets, fov_half)
    sino = [det_px, det_px, geom.shape[0]]

    cache.mkdir(parents=True, exist_ok=True)
    fgt, fab = cache / "gt_norm.npy", cache / "absorb.npy"
    if fgt.exists() and fab.exists():
        gt_norm = np.load(fgt)
        absorb = torch.tensor(np.load(fab), device="cuda")
        print(f"Loaded cache {cache}", flush=True)
    else:
        print("Building phantom (exp10b t1) ...", flush=True)
        a = targs
        base, radii = T.pack_cross_section(R, a.fvf, a.diam_mean_um, a.diam_std_um, a.diam_min_um, a.diam_max_um,
                                           a.pack_seed, a.overlap_tol_um)
        K = max(4, int(round(nz * vox / a.waypoint_spacing_um)) + 1)
        cfg = T.wander_uniform(base, radii, nz, R, a.step_um, K, revert=a.revert, persistence=a.persistence,
                               tol=a.overlap_tol_um, seed=a.wave_seed)
        from phantom_sim.phantom import voxelize_config
        obj = voxelize_config(cfg, radii, (n_tr, n_tr), voxel_um=vox, axis=0, mu_fibre=mu_f, mu_matrix=mu_m,
                              supersample=4)
        obj *= disc[None]
        gt_norm = (obj / mu_f).astype(np.float32)
        pid, _ = make_plenoptic_projector(padded, geom, sinogram_size=sino, super_sampling=a.super_sampling)
        A2 = XrayOperator(pid)
        with torch.no_grad():
            absorb = A2(torch.tensor(np.pad(obj, ((pad_d, pad_d), (pad_t, pad_t), (pad_t, pad_t))),
                                     device="cuda")).detach()
        delete_projector(pid)
        np.save(fgt, gt_norm)
        np.save(fab, absorb.cpu().numpy())
        print(f"  {radii.size} fibres; projections {tuple(absorb.shape)} cached", flush=True)
    return dict(gt_norm=gt_norm, absorb=absorb, disc=disc, cov=cov, geom=geom, padded=padded, obj_sl=obj_sl,
                sino=sino, mu_f=mu_f, mu_m=mu_m, nz=nz, n_tr=n_tr)


def main(argv=None):
    args = build_parser().parse_args(argv)
    import torch
    from phantom_sim.geometry import make_plenoptic_projector, XrayOperator
    from phantom_sim.fastrecon import Monitor, SOLVERS, noise_var_estimate, fibre_slopes, DirPenalty, n_diffs

    if args.make_phase:
        make_phase_poly(Path(args.cache), args.make_phase, args.phase_spectrum, args.al_mm, args.src_fwhm_um,
                        args.e_min, args.e_max, args.e_step)
        return
    P = (problem_glass if args.problem == "glass260703" else problem)(Path(args.cache), args.smoke)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = json.load(open(args.configs, encoding="utf-8"))
    if args.only:
        configs = [c for c in configs if c["name"] in args.only]
    needed = ({(c.get("init") or {}).get("from") for c in configs} | {(c.get("dir") or {}).get("from") for c in configs}) - {None}

    obj_sl, disc = P["obj_sl"], P["disc"]
    disc_t = torch.tensor(disc, device="cuda")
    gt = torch.tensor(P["gt_norm"], device="cuda")
    g_in = gt[:, disc_t]
    g0 = g_in - g_in.mean()
    g0n = torch.linalg.vector_norm(g0)
    ratio = P["mu_m"] / P["mu_f"]
    fib = gt > 0.999
    mat = disc_t[None] & (torch.abs(gt - ratio) < 1e-6)
    gt_fib_in = g_in > 0.5 * (1.0 + ratio)
    # resin right next to a fibre (1-voxel ring) vs resin >= 4 voxels away: a dark ring = void-like artefact
    fb = (gt > 0.5).float()[:, None]
    near = torch.nn.functional.max_pool2d(fb, 3, 1, 1)[:, 0] > 0
    far3 = torch.nn.functional.max_pool2d(fb, 7, 1, 3)[:, 0] > 0
    rim = mat & near
    bulk = mat & ~far3
    del fb, near, far3
    cov_masks = {int(c): torch.tensor(disc & (P["cov"] == c), device="cuda") for c in np.unique(P["cov"][disc])}
    zc, yc = P["nz"] // 2, P["n_tr"] // 2

    def pear(v, g):
        a = v - v.mean()
        b = g - g.mean()
        return float(torch.sum(a * b) / torch.clamp(torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b),
                                                     min=1e-20))

    def corr_fn(x):
        v = x[obj_sl][:, disc_t]
        a = v - v.mean()
        return torch.sum(a * g0) / torch.clamp(torch.linalg.vector_norm(a) * g0n, min=1e-20)

    def otsu(v):
        m, s = float(v.mean()), float(v.std())
        lo, hi = m - 4 * s, m + 4 * s
        h = torch.histc(v.clamp(lo, hi), bins=256, min=lo, max=hi).double()
        c = (torch.arange(256, device="cuda", dtype=torch.float64) + 0.5) * (hi - lo) / 256 + lo
        w0 = torch.cumsum(h, 0)
        w1 = w0[-1] - w0
        m0 = torch.cumsum(h * c, 0) / torch.clamp(w0, min=1)
        m1 = (torch.sum(h * c) - torch.cumsum(h * c, 0)) / torch.clamp(w1, min=1)
        bc = w0 * w1 * (m0 - m1) ** 2
        k = int(torch.argmax(bc))
        tot = float(torch.sum(h * (c - torch.sum(h * c) / w0[-1]) ** 2)) * float(w0[-1])
        return float(c[k] + 0.5 * (hi - lo) / 256), float(bc[k]) / max(tot, 1e-30)

    def metrics(x):
        r = x[obj_sl]
        v = r[:, disc_t]
        res = {"corr_sample": pear(v, g_in)}
        for c, m2 in cov_masks.items():
            res[f"corr_cov{c}"] = pear(r[:, m2], gt[:, m2])
        mf, mm, sm = float(r[fib].mean()), float(r[mat].mean()), float(r[mat].std())
        res.update(fibre_mean=mf, matrix_mean=mm, matrix_std=sm, cnr=(mf - mm) / sm if sm > 0 else None,
                   contrast_ratio=(mf - mm) / (1.0 - ratio))
        thr, eta = otsu(v)
        pred = v > thr
        inter = float(torch.sum(pred & gt_fib_in))
        res["dice_otsu"] = 2 * inter / max(float(pred.sum() + gt_fib_in.sum()), 1.0)
        res["otsu_thr"] = thr
        res["otsu_eta"] = eta  # GT-free two-phase separability, sigma_between^2 / sigma_total^2
        mb = float(r[bulk].mean()) if bool(bulk.any()) else mm
        res["rim_dip"] = (mb - float(r[rim].mean())) / max(mf - mb, 1e-12)  # > 0: dark rings round fibres
        res["void_frac"] = float((r[mat] < 0.5 * mm).float().mean())  # resin voxels below half the resin level
        return res

    ops = {}

    def op(ss):
        if ss not in ops:
            if "make_op" in P:
                ops[ss] = P["make_op"](ss)
            else:
                pid, _ = make_plenoptic_projector(P["padded"], P["geom"], sinogram_size=P["sino"], super_sampling=ss)
                ops[ss] = XrayOperator(pid)
        return ops[ss]

    data = {}

    def phase_meta(tag):
        f = P["cache"] / ("phase_meta.json" if tag in (None, "mono16") else f"phase_meta_{tag}.json")
        return json.load(open(f))

    def paganin(t, ratio_um, tag=None):
        """Two-material Paganin on transmission projections (rows, n_proj, cols); returns -log."""
        meta = phase_meta(tag)
        padc = 128
        nd = t.shape[0]
        fq = torch.fft.fftfreq(nd + 2 * padc, d=meta["pix_sample_um"], device="cuda")
        filt = 1.0 / (1.0 + 4.0 * math.pi ** 2 * meta["z_eff_um"] * ratio_um * (fq[:, None] ** 2 + fq[None, :] ** 2))
        out = torch.empty_like(t)
        for k0 in range(0, t.shape[1], 64):
            k1 = min(t.shape[1], k0 + 64)
            x = torch.nn.functional.pad(t[:, k0:k1, :].permute(1, 0, 2).unsqueeze(1), (padc,) * 4,
                                        mode="replicate")[:, 0]
            x = torch.fft.ifft2(torch.fft.fft2(x) * filt).real[:, padc:padc + nd, padc:padc + nd]
            out[:, k0:k1, :] = (-torch.log(torch.clamp(x, min=1e-6))).permute(1, 0, 2)
        return out

    def get_data(i0, seed, kind="abs", flat_noise=None, pag_scale=1.0, tag=None):
        key = (i0, seed, kind, flat_noise, pag_scale, tag)
        if key not in data:
            fn = P.get("flat_noise", False) if flat_noise is None else flat_noise
            if kind == "abs":
                tclean = torch.exp(-P["absorb"])
            else:
                pf = P["phase_file"] if tag in (None, "mono16") else P["cache"] / f"trans_phase_{tag}.npy"
                tclean = torch.tensor(np.load(pf), device="cuda")
            if i0 > 0:
                gen = torch.Generator(device="cuda").manual_seed(int(seed))
                counts = torch.poisson(i0 * tclean, generator=gen)
                cc = torch.clamp(counts, min=1.0)
                if fn:  # an independent noisy flat per projection, as in the real per-position flats
                    flat = torch.clamp(torch.poisson(torch.full_like(cc, i0), generator=gen), min=1.0)
                    s2 = float(torch.mean(1.0 / cc + 1.0 / flat)) / P["mu_f"] ** 2
                else:
                    flat = torch.full_like(cc, i0)
                    s2 = float(torch.mean(1.0 / cc)) / P["mu_f"] ** 2
                t = cc / flat
                del counts, cc, flat
            else:
                t, s2 = tclean, 0.0
            del tclean
            if kind == "phase_pag":
                b = paganin(t, phase_meta(tag)["paganin_ratio_um"] * pag_scale, tag) / P["mu_f"]
            else:
                b = -torch.log(t) / P["mu_f"]
            del t
            est, mad = noise_var_estimate(b)
            print(f"noise i0={i0:g}: sigma2 true {s2:.5g}, estimate {est:.5g} (MAD {mad:.5g})", flush=True)
            data.clear()  # keep one noise level on the GPU
            data[key] = (b, s2, est, mad)
        return data[key]

    np.savez_compressed(out / "gt_slices.npz", gt_xy=P["gt_norm"][zc], gt_xz=P["gt_norm"][:, yc, :], cov=P["cov"],
                        disc=disc)
    kept = {}
    for c in configs:
        name = c["name"]
        sub = out / name
        if (sub / "metrics.json").exists() and name not in needed:
            print(f"--- skip {name} (done)", flush=True)
            continue
        b, s2, s2est, s2mad = get_data(float(c.get("i0", 0)), int(c.get("noise_seed", args.noise_seed)),
                                       c.get("data", "abs"), c.get("flat_noise"), float(c.get("pag_scale", 1.0)),
                                       c.get("phase_tag"))
        A = op(int(c.get("ss", 1)))
        x0 = None
        if c.get("init"):
            src = kept.get(c["init"]["from"])
            if src is None:
                print(f"--- skip {name}: init {c['init']} not available", flush=True)
                continue
            x0 = src[c["init"].get("rule", "final")].cuda()
        mon = Monitor(corr_fn, sigma2=s2, sigma2_est=s2est if s2 > 0 else 0.0, snap_its=c.get("snap_its"),
                      snap_cpu=b.numel() > 2e7 or P["gt_norm"].size > 1e8)
        solver = c.get("solver", "fista")
        lower, upper = c.get("lower", 0.0), c.get("upper")
        if c.get("box"):  # per-voxel prior from the (known) rod support
            sup = torch.zeros(tuple(A.vol_shape), device="cuda")
            sup[obj_sl] = disc_t[None].float()
            if c["box"] == "support":  # x = 0 outside the rod, unconstrained above inside
                lower, upper = 0.0, sup * (upper if upper is not None else 1e6)
            elif c["box"] == "sample":  # two-phase box: matrix <= x <= fibre inside, 0 outside
                lower = sup * float(c.get("box_lo", ratio))
                upper = sup * float(upper if upper is not None else 1.0)
            del sup
        zr = (obj_sl[0].start, obj_sl[0].stop) if c.get("tv_zr") else None
        support = None
        if c.get("support"):  # known support for CG: rod disc x object depth
            support = torch.zeros(tuple(A.vol_shape), device="cuda")
            support[obj_sl] = disc_t[None].float()
        w_cfg = tuple(c.get("w", (0.0, 0.0, 0.0)))
        dirpen, dir_info = None, {}
        if c.get("dir"):  # orientation-aware fibre-axis penalty replaces the plain dim-0 term
            dc = c["dir"]
            sk = dict(sig_xy=dc.get("sig_xy", 1.5), sig_z=dc.get("sig_z", 8.0), max_slope=dc.get("max_slope", 0.2))
            gpad = torch.zeros(tuple(A.vol_shape), device="cuda")
            gpad[obj_sl] = gt
            gsy, gsx = fibre_slopes(gpad, **sk)
            if dc["src"] == "gt":
                sy, sx = gsy, gsx
            else:
                sy, sx = fibre_slopes(kept[dc["from"]][dc.get("rule", "final")].cuda(), **sk)
                fm = torch.zeros_like(gpad, dtype=torch.bool)
                fm[obj_sl] = fib
                dir_info = {"slope_mae": float(torch.mean(torch.hypot(sy[fm] - gsy[fm], sx[fm] - gsx[fm]))),
                            "slope_gt_mean": float(torch.mean(torch.hypot(gsy[fm], gsx[fm])))}
                print(f"  slopes: MAE vs GT {dir_info['slope_mae']:.4f} (GT mean |slope| "
                      f"{dir_info['slope_gt_mean']:.4f})", flush=True)
            dirpen = DirPenalty(tuple(A.vol_shape), sy, sx, w=w_cfg[0], zr=zr,
                                n_norm=n_diffs(tuple(A.vol_shape))[0])
            w_cfg = (0.0, w_cfg[1], w_cfg[2])
            del gpad, gsy, gsx, sy, sx
        kw = dict(zr=zr, support=support, dirpen=dirpen, n_iter=int(c.get("n_iter", 300)), w=w_cfg,
                  huber=c.get("huber"), lower=lower, upper=upper, lr=c.get("lr", 5e-2),
                  restart=c.get("restart", True), x0=x0, patience=c.get("patience", 10), cooldown=c.get("cooldown", 0),
                  stop_when_done=c.get("stop_when_done", solver != "adam"))
        if solver != "fista":
            kw.pop("restart")
        print(f"=== {name}: {json.dumps({k: v for k, v in c.items() if k != 'name'})}  sigma2={s2:.4g}", flush=True)
        t0 = time.time()
        SOLVERS[solver](A, b, mon, **kw)
        t_tot = time.time() - t0
        res = {"config": c, "sigma2": s2, "sigma2_est": s2est, "sigma2_mad": s2mad, "wall_s": t_tot, "dir": dir_info, "rules": {},
               "history": mon.hist}
        sl = {}
        for rule, info in mon.fired.items():
            x = mon.snaps[rule].cuda()
            res["rules"][rule] = info | metrics(x)
            sl[f"{rule}__xy"] = x[obj_sl][zc].cpu().numpy().astype(np.float16)
            sl[f"{rule}__xz"] = x[obj_sl][:, yc, :].cpu().numpy().astype(np.float16)
        if name in needed:
            kept[name] = {k: v.cpu() for k, v in mon.snaps.items()}
        sub.mkdir(exist_ok=True)
        np.savez_compressed(sub / "slices.npz", **sl)
        with open(sub / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        line = "  ".join(f"{k}:it{v['it']} c{v['corr_sample']:.3f} d{v['dice_otsu']:.3f}"
                         for k, v in res["rules"].items())
        print(f"  {t_tot:.0f} s | {line}", flush=True)
        del mon
        torch.cuda.empty_cache()
    print("SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
