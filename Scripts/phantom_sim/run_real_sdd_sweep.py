"""Real 260703 Zpos1: does the 2026-10-08 pin-cal refit geometry (SDD 1124.46 mm) reconstruct better than 1171.57?

One-parameter family t between the two calibrations (t = 0: SOD 129.24 / SDD 1171.57 / ranges 22.0 / 177.4, the
geometry of every recon so far; t = 1: refit, source at xs = -1.367 so SOD = xs0 + 1.367, SDD 1124.46, ranges
22.2 / 167.8 as in the poslog). SOD, SDD and the source range are interpolated linearly in t; the detector range is
always det = src * (SDD / SOD - 1) so the sample stays in focus (z_focus = 0; never change one alone). At t = 0 the
literal 177.4 is used so that point reproduces the existing recons exactly.

Per geometry, the same data (exp8 loader, position 0) and two recipes at projector super-sampling 1:
  adam: the exp8 recipe (Adam lr 2e-4, tvz 5e3, clamp [-1e-5, 100], 200 it), also gives the sample support
  cg:   exp12 best fast recipe cg_zrsup_tvz5e6 (CG, tvz 5e6, no z-penalty across the faces, unknowns on the support)
Scored WITHOUT any reference recon: data misfit mean((Ax-b)^2) at equal iteration counts (the geometry that explains
the measured projections best fits them best), the registration-free CT statistics (realstats; CT 260707: void-like
1.5 %, fibre fraction 0.62), and the sample size (support depth along the beam and footprint width; CT: 507 slices
x 2 um = 1.01 mm, 1 mm cube). Output per geometry: <out>/<tag>/metrics.json, views.npz. Resumable.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import matplotlib  # before torch (CXXABI on DTU HPC conda envs)

matplotlib.use("Agg")

from phantom_sim.run_real_fastrecon import VIEWS, paper_view  # noqa: E402
from phantom_sim import realstats  # noqa: E402  (scipy before torch: CXXABI on DTU HPC)
from phantom_sim.run_real_sweep import auto_support  # noqa: E402

SDD_A, SOD_A, SRC_A, DET_A = 1171.57, 129.24, 22.0, 177.4  # calibration in use (2026-05)
SDD_B, X0_B, SRC_B = 1124.4611, -1.3670, 22.2  # pin-cal refit 2026-10-08 (final.json), poslog source range


def geometry(t, xs0):
    sod_b = xs0 - X0_B
    sod = SOD_A + t * (sod_b - SOD_A)
    sdd = SDD_A + t * (SDD_B - SDD_A)
    src = SRC_A + t * (SRC_B - SRC_A)
    det = DET_A if t == 0 else src * (sdd / sod - 1.0)
    zf = sdd / (1.0 + det / src) - sod
    return dict(t=t, sod=sod, sdd=sdd, src_range=src, det_range=det, M=sdd / sod, z_focus_mm=zf)


def build_projector(g, super_sampling=1):
    """run_real_fastrecon.build_projector with the four geometry numbers exposed (mm -> 2 um voxels)."""
    import phantom_sim.run_plenoptic_dose as d
    px = d.recon_pixel_size
    sr, dr, n = g["src_range"] * 1e3 / px, g["det_range"] * 1e3 / px, d.GRID_N
    src = np.meshgrid(np.linspace(-sr, sr, n), np.linspace(sr, -sr, n), indexing="ij")
    src = np.flip(np.stack([c.flatten() for c in src], axis=0), 0)
    det = np.meshgrid(np.linspace(dr, -dr, n), np.linspace(-dr, dr, n), indexing="ij")
    det = np.flip(np.stack([c.flatten() for c in det], axis=0), 0)
    pid, _ = d.setup_astra_plenoptic(
        vol_recon_size=d.CT_vol_size, src_vu_pix=src, det_vu_pix=det, vol_z0_pix=g["sod"] * 1e3 / px,
        detector_z=g["sdd"] * 1e3 / px, pixel_size_x=d.pixel_size_x, pixel_size_y=d.pixel_size_y,
        sinogram_size=[256, 256, det.shape[-1]], super_sampling=super_sampling, vol_z_offset_pix=d.vol_z_offset_pix)
    return pid


def footprint_width_um(vol, z):
    m = realstats.sample_mask(np.asarray(vol[z]), erode_px=0)
    ys, xs = np.nonzero(m)
    return dict(area_mm2=float(m.sum()) * 4e-6, width_x_um=float(np.ptp(xs) + 1) * 2.0,
                width_y_um=float(np.ptp(ys) + 1) * 2.0, eq_side_um=float(np.sqrt(m.sum())) * 2.0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--ts", nargs="+", type=float, default=[1.0, 0.0, 0.75, 0.5, 0.25, 1.25, -0.25],
                   help="geometry parameter values (1 = refit 1124.46, 0 = 1171.57); run in this order")
    p.add_argument("--adam-iter", type=int, default=200)
    p.add_argument("--cg-iter", type=int, default=150)
    p.add_argument("--smoke", action="store_true", help="3 iterations, first t only")
    args = p.parse_args(argv)

    import torch
    import phantom_sim.run_plenoptic_dose as d
    from phantom_sim.fastrecon import Monitor, SOLVERS, noise_var_estimate

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    img_dir = d._find_img_dir(d.DATA_ROOT, d.DATASET, d.PATTERN)
    log_dir = os.path.join(img_dir, "ADVACAM_LOG")
    if not os.path.isdir(log_dir):
        log_dir = img_dir
    scans, flats, dead, unique_xs, _, _ = d.load_plenoptic_with_flats(img_dir, log_dir, d.PATTERN)
    xs0 = float(unique_xs[0])
    b = d.normalize_to_sinogram(scans[unique_xs[0]], flats[unique_xs[0]], dead).cuda()
    del scans, flats
    s2est, _ = noise_var_estimate(b)
    print(f"data {tuple(b.shape)} in {time.time() - t0:.0f} s; position 0 xs = {xs0:g} mm (all xs {list(unique_xs)}); "
          f"noise estimate {s2est:.4g}", flush=True)
    if abs(xs0 - 130.0) > 1.0:
        print(f"WARNING: position 0 xs {xs0:g} is not ~130 mm; refit SOD = xs0 + 1.367 = {xs0 - X0_B:.3f}", flush=True)

    ts = args.ts[:1] if args.smoke else args.ts
    for t in ts:
        g = geometry(t, xs0)
        tag = f"t{t:+.2f}_sdd{g['sdd']:.2f}"
        if (out / tag / "metrics.json").exists():
            print(f"skip {tag} (done)", flush=True)
            continue
        print(f"=== {tag}: " + ", ".join(f"{k} {v:.4f}" for k, v in g.items()), flush=True)
        pid = build_projector(g, 1)
        A = d.XrayOperator(pid)
        res = {"geometry": g, "xs0": xs0, "sigma2_est": s2est, "recipes": {}}
        views = {}
        n_adam = 3 if args.smoke else args.adam_iter
        n_cg = 3 if args.smoke else args.cg_iter

        # 1) exp8 Adam recipe, all iterations (equal-iteration misfit), then the support from it
        mon = Monitor(lambda x: 0.0, dx_tols=(), obj_tols=(), snap_cpu=True, keep_oracle=False)
        t1 = time.time()
        xa = SOLVERS["adam"](A, b, mon, n_iter=n_adam, w=(5e3, 0.0, 0.0), lower=-1e-5, upper=100.0, lr=2e-4,
                             patience=5, cooldown=5, stop_when_done=False)
        recipes = {"adam": (mon, time.time() - t1, xa)}
        sup, (z0s, z1s) = auto_support(xa, thr=0.3, close=15, dil=5)

        # 2) exp12 best fast recipe on that support
        mon = Monitor(lambda x: 0.0, dx_tols=(), obj_tols=(1e-3,), snap_cpu=True, keep_oracle=False,
                      snap_its={60})
        t1 = time.time()
        xc = SOLVERS["cg"](A, b, mon, n_iter=n_cg, w=(5e6, 0.0, 0.0), stop_when_done=False, zr=(z0s, z1s),
                           support=sup)
        recipes["cg"] = (mon, time.time() - t1, xc)

        # statistics slices: 9 evenly spaced inside the support depth, 25 slices from each face
        zst = [int(round(z)) for z in np.linspace(z0s + 30, z1s - 30, 9)]
        res["support"] = {"z0": z0s, "z1": z1s, "depth_um": (z1s - z0s - 11) * 2.0,
                          "footprint_frac": float(sup[(z0s + z1s) // 2].mean())}
        res["stat_slices"] = zst
        for name, (m, wall, x) in recipes.items():
            hist = m.hist
            snaps = {"final": x.detach().cpu()} | {k: v for k, v in m.snaps.items() if k != "final"}
            entry = {"wall_s": wall, "data_loss_hist": hist["data_loss"], "iter_hist": hist["iter"],
                     "data_loss_last": hist["data_loss"][-1], "rules": {}}
            for rule, xs in snaps.items():
                xn = xs.numpy()
                info = dict(m.fired.get(rule, {"it": hist["iter"][-1]}))
                info.pop("corr", None)
                st = realstats.volume_stats(xn, zst)
                st.pop("per_slice", None)
                info["stats"] = st
                info["footprint"] = footprint_width_um(xn, zst[len(zst) // 2])
                entry["rules"][rule] = info
                if rule in ("final", "obj_0.001", "it60"):
                    for k, v in VIEWS.items():
                        views[f"{name}__{rule}__{k}"] = paper_view(xn, *v).astype(np.float32)
                    views[f"{name}__{rule}__xy_mid"] = np.ascontiguousarray(xn[zst[len(zst) // 2]])
            res["recipes"][name] = entry
            s = entry["rules"]["final"]["stats"]
            print(f"  {name}: {wall:.0f} s, misfit {entry['data_loss_last']:.6g}, void-like {100 * s['void_frac']:.1f} %, "
                  f"fibre frac {s['fibre_frac']:.3f}, d_med {s['d_med_um']:.1f} um, footprint "
                  f"{entry['rules']['final']['footprint']['eq_side_um']:.0f} um, depth {res['support']['depth_um']:.0f} um",
                  flush=True)
        sub = out / tag
        sub.mkdir(exist_ok=True)
        np.savez_compressed(sub / "views.npz", **views)
        with open(sub / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        import astra
        del A, xa, xc, recipes, sup, mon
        astra.projector3d.delete(pid)
        torch.cuda.empty_cache()
    print("SDD SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
