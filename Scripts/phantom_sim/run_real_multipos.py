"""Real 260703: CG + fixes + two-phase step on ONE position (Zpos1) and on ALL FOUR positions jointly.

The four xs planes of 260703 are the same cube moved along the beam, so the plenoptic focal plane sits at a
different depth in each. The joint recon stacks the four sinograms under one volume (one cone_vec projector per
plane, the data term is the mean over all planes). Full measured counts, no thinning, no added noise.

Recipe (exp11 / exp12): CG on mean((Ax-b)^2) + wz * mean(diff_z(x)^2) with (1) no z-penalty across the sample
entry / exit faces and (2) unknowns restricted to the auto support (from the exp8 recon), stopped by the
objective plateau rule; then the resin / fibre levels are read off that first pass (Otsu class medians inside the
sample) and a warm FISTA step runs with a per-voxel box: 'twophase' = resin <= x <= fibre inside the support
(no voids possible), 'upper' = 0 <= x <= fibre inside (voids still possible). x = 0 outside the support.

Plane geometry: plane k = position 0 with the source-to-volume distance increased by e_k voxels (the notebook's
extra_z_distance_voxels = [141, 306, 503]). The notebook also moved the detector by -e_k ('notebook'); a sample
moved along the beam keeps the source-detector distance ('physical'). --geom auto picks e_k and the detector
convention per plane by the data residual of the exp8 position-0 recon (no position refinement, unlike the
delivered recon).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import matplotlib  # before torch (CXXABI on DTU HPC conda envs)

matplotlib.use("Agg")

from phantom_sim.run_real_fastrecon import paper_view, load_pt_volume  # noqa: E402
from phantom_sim.realstats import volume_stats  # noqa: E402  (scipy before torch)

NOTEBOOK_E_VOX = [0, 141, 306, 503]
ZST = list(range(75, 476, 50))  # statistics slices (inside the 1 mm sample depth), as run_real_sweep
VIEWS = {"XY z=400": ("xy", 400), "XY z=250": ("xy", 250), "XZ y=420": ("xz", 420)}
DEPTH = {f"XY z={z}": ("xy", z) for z in (100, 200, 300, 400, 500)}


def build_plane_projector(e_vox, det_mode, super_sampling=1):
    """run_real_fastrecon.build_projector for a plane whose sample sits e_vox further from the source."""
    import phantom_sim.run_plenoptic_dose as d
    source_range = d.SOURCE_RANGE_MM_FIXED * 1e3 / d.recon_pixel_size
    det_range = d.DET_RANGE_MM_FIXED * 1e3 / d.recon_pixel_size
    n = d.GRID_N
    src = np.meshgrid(np.linspace(-source_range, source_range, n),
                      np.linspace(source_range, -source_range, n), indexing="ij")
    src = np.flip(np.stack([c.flatten() for c in src], axis=0), 0)
    det = np.meshgrid(np.linspace(det_range, -det_range, n),
                      np.linspace(-det_range, det_range, n), indexing="ij")
    det = np.flip(np.stack([c.flatten() for c in det], axis=0), 0)
    sod = d.z_voxels_downscale * 12.924e4 / d.recon_pixel_size + d.z_pos_offset
    sdd = d.z_voxels_downscale * 117.157e4 / d.recon_pixel_size - d.z_pos_offset
    pid, _ = d.setup_astra_plenoptic(
        vol_recon_size=d.CT_vol_size, src_vu_pix=src, det_vu_pix=det, vol_z0_pix=sod + e_vox,
        detector_z=sdd - (e_vox if det_mode == "notebook" else 0.0), pixel_size_x=d.pixel_size_x,
        pixel_size_y=d.pixel_size_y, sinogram_size=[256, 256, det.shape[-1]], super_sampling=super_sampling,
        vol_z_offset_pix=d.vol_z_offset_pix)
    return pid


class StackOp:
    """Several plenoptic planes under one volume: sinograms concatenated along the projection axis (dim 1)."""

    def __init__(self, ops):
        self.ops = ops
        self.vol_shape = ops[0].vol_shape
        self.n = [int(A.proj_shape[1]) for A in ops]
        self.proj_shape = (ops[0].proj_shape[0], sum(self.n), ops[0].proj_shape[2])

    def __call__(self, x):
        return self.ops[0](x) if len(self.ops) == 1 else torch.cat([A(x) for A in self.ops], dim=1)

    def T(self, y):
        if len(self.ops) == 1:
            return self.ops[0].T(y)
        out, i = None, 0
        for A, n in zip(self.ops, self.n):
            v = A.T(y[:, i:i + n].contiguous())
            out = v if out is None else out.add_(v)
            i += n
        return out


def all_views(vol):
    return {k: paper_view(vol, *v).astype(np.float32) for k, v in (VIEWS | DEPTH).items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--ref", required=True, help="exp8 dose_f1_full.pt (support + geometry check only)")
    p.add_argument("--paper-ref", required=True, help="delivered Zpos1 recon (views + stats only)")
    p.add_argument("--runs", nargs="+", default=["pos1:0", "pos4:0,1,2,3"], help="name:plane,plane,...")
    p.add_argument("--wz", type=float, default=5e6)
    p.add_argument("--cg-iter", type=int, default=150)
    p.add_argument("--tp-iter", type=int, default=50)
    p.add_argument("--geom", choices=["auto", "notebook", "physical"], default="auto")
    p.add_argument("--e-vox", type=float, nargs="+", default=None,
                   help="fixed e_k for planes 1.. (with --geom notebook / physical), e.g. from an earlier auto run")
    p.add_argument("--save-volumes", action="store_true", help="float16 .npy of every stage (680 MB each)")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    global torch
    import torch
    import phantom_sim.run_plenoptic_dose as d
    from phantom_sim.fastrecon import Monitor, noise_var_estimate, box_, solve_cg, solve_fista
    from phantom_sim.run_real_sweep import auto_support

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args)}

    ref = torch.tensor(load_pt_volume(args.ref), device="cuda")
    paper = load_pt_volume(args.paper_ref)
    if not (out / "ref_views.npz").exists():
        rn = ref.cpu().numpy()
        np.savez_compressed(out / "ref_views.npz", **{f"exp8__{k}": v for k, v in all_views(rn).items()},
                            **{f"paper__{k}": v for k, v in all_views(paper).items()})
        json.dump({"exp8_ref": volume_stats(rn, ZST), "delivered_paper": volume_stats(paper, ZST)},
                  open(out / "ref_stats.json", "w", encoding="utf-8"), indent=1)
        del rn
    del paper

    t0 = time.time()
    img_dir = d._find_img_dir(d.DATA_ROOT, d.DATASET, d.PATTERN)
    log_dir = os.path.join(img_dir, "ADVACAM_LOG")
    if not os.path.isdir(log_dir):
        log_dir = img_dir
    scans, flats, dead, unique_xs, _, diag = d.load_plenoptic_with_flats(img_dir, log_dir, d.PATTERN)
    sinos = [d.normalize_to_sinogram(scans[xs], flats[xs], dead) for xs in unique_xs]  # CPU
    del scans, flats
    pos, xs_per = diag["pos"], diag["xs_per"]
    plane_info = []
    for k, xs in enumerate(unique_xs):
        sel = xs_per == xs
        info = {"xs_mm": float(xs), "dxs_vox": float((xs - unique_xs[0]) * 1e3 / d.recon_pixel_size)}
        for key in ("xd", "ys", "zs", "yd", "zd"):
            if key in pos:
                v = pos[key][sel]
                info[key] = [float(v.min()), float(v.max())]
        plane_info.append(info)
        print(f"plane {k}: {json.dumps(info)}", flush=True)
    print(f"data: {len(sinos)} planes, sinogram {tuple(sinos[0].shape)}, {time.time() - t0:.0f} s", flush=True)
    log["planes"] = plane_info

    # ---- plane geometry: e_k and detector convention -----------------------------------------------
    geo = [(0.0, "physical")]
    log["geom_check"] = []
    for k in range(1, len(sinos)):
        e_nb = NOTEBOOK_E_VOX[k] if k < len(NOTEBOOK_E_VOX) else plane_info[k]["dxs_vox"]
        if args.e_vox:
            e_nb = args.e_vox[k - 1]
        if args.geom != "auto":
            geo.append((float(e_nb), args.geom))
            continue
        b = sinos[k].cuda()
        cands = sorted({float(e_nb + o) for o in (-90, -60, -30, 0, 30, 60, 90)} | {0.0,
                       round(plane_info[k]["dxs_vox"]), -float(e_nb)})
        best = None
        for mode in ("physical", "notebook"):
            for e in cands:
                import astra
                pid = build_plane_projector(e, mode)
                A = d.XrayOperator(pid)
                with torch.no_grad():
                    r = float(torch.mean((A(ref) - b) ** 2))
                astra.projector3d.delete(pid)
                log["geom_check"].append({"plane": k, "mode": mode, "e_vox": e, "resid": r})
                print(f"  geom plane {k} {mode:9s} e {e:+7.1f} vox: resid {r:.5g}", flush=True)
                if best is None or r < best[0]:
                    best = (r, e, mode)
        del b
        torch.cuda.empty_cache()
        geo.append((best[1], best[2]))
        print(f"plane {k}: chose e {best[1]:+.1f} vox ({best[2]}), notebook {e_nb}, poslog dxs "
              f"{plane_info[k]['dxs_vox']:+.1f}", flush=True)
    log["geom"] = [{"e_vox": e, "det_mode": m} for e, m in geo]
    json.dump(log, open(out / "log.json", "w", encoding="utf-8"), indent=1)

    support, (z0s, z1s) = auto_support(ref, thr=0.3, close=15, dil=5)
    zr = (z0s, z1s)
    sup_np = support.cpu().numpy()
    del ref
    torch.cuda.empty_cache()

    for spec in args.runs:
        name, planes = spec.split(":")
        planes = [int(v) for v in planes.split(",")]
        rd = out / name
        if (rd / "metrics.json").exists():
            print(f"--- skip {name} (done)", flush=True)
            continue
        rd.mkdir(exist_ok=True)
        ops = [d.XrayOperator(build_plane_projector(*geo[k])) for k in planes]
        A = StackOp(ops)
        b = torch.cat([sinos[k] for k in planes], dim=1).cuda()
        s2est, s2mad = noise_var_estimate(b)
        print(f"=== {name}: planes {planes}, b {tuple(b.shape)}, noise estimate {s2est:.4g}", flush=True)
        res = {"planes": planes, "geom": [geo[k] for k in planes], "sigma2_est": s2est, "stages": {}}
        views = {"support": all_views(sup_np)}
        w = (args.wz, 0.0, 0.0)

        # stage 1: CG + no-face z-penalty + support
        t1 = time.time()
        mon = Monitor(lambda x: 0.0, sigma2_est=s2est, dx_tols=(3e-3,), obj_tols=(1e-3,), snap_cpu=True,
                      keep_oracle=False)
        solve_cg(A, b, mon, n_iter=3 if args.smoke else args.cg_iter, w=w, zr=zr, support=support)
        rule = "obj_0.001" if "obj_0.001" in mon.fired else "final"
        x_cg = mon.snaps[rule]
        t_cg = time.time() - t1
        xn = x_cg.numpy()
        st = volume_stats(xn, ZST)
        res["stages"]["cg"] = {"rule": rule, "it": mon.fired[rule]["it"], "time_s": t_cg, "stats": st,
                               "history": mon.hist}
        views["cg"] = all_views(xn)
        if args.save_volumes:
            np.save(rd / "cg.npy", xn.astype(np.float16))
        resin, fibre = st["resin"], st["fibre"]
        print(f"  CG {rule} it {mon.fired[rule]['it']} {t_cg:.0f} s: void {100 * st['void_frac']:.1f}% "
              f"near {100 * st['void_near_fibre']:.1f}% ff {st['fibre_frac']:.2f}; levels resin {resin:.4g} "
              f"fibre {fibre:.4g}", flush=True)
        del mon, xn

        # stage 2: warm FISTA with the two-phase box (and the upper-only variant)
        for tag, lo in (("twophase", resin), ("upper", 0.0)):
            lower = support * float(lo) if lo else 0.0
            upper = support * float(fibre)
            t2 = time.time()
            mon = Monitor(lambda x: 0.0, sigma2_est=s2est, dx_tols=(3e-3,), obj_tols=(1e-3,), snap_cpu=True,
                          keep_oracle=False)
            x0 = box_(x_cg.cuda(), lower, upper)
            solve_fista(A, b, mon, n_iter=3 if args.smoke else args.tp_iter, w=w, zr=zr, lower=lower, upper=upper,
                        x0=x0, stop_when_done=False)
            del x0
            xn = mon.snaps["final"].numpy()
            st2 = volume_stats(xn, ZST)
            res["stages"][tag] = {"rule": "final", "it": mon.fired["final"]["it"], "time_s": t_cg + time.time() - t2,
                                  "box": [float(lo), float(fibre)], "stats": st2, "history": mon.hist}
            views[tag] = all_views(xn)
            if args.save_volumes:
                np.save(rd / f"{tag}.npy", xn.astype(np.float16))
            print(f"  {tag} box [{lo:.4g}, {fibre:.4g}] {time.time() - t2:.0f} s: void {100 * st2['void_frac']:.1f}% "
                  f"near {100 * st2['void_near_fibre']:.1f}% ff {st2['fibre_frac']:.2f}", flush=True)
            del mon, xn, lower, upper
            torch.cuda.empty_cache()

        np.savez_compressed(rd / "views.npz", **{f"{s}__{k}": v for s, vv in views.items() for k, v in vv.items()})
        json.dump(res, open(rd / "metrics.json", "w", encoding="utf-8"), indent=1)
        import astra
        for A_ in ops:
            astra.projector3d.delete(A_.projector_id)
        del A, ops, b, x_cg
        torch.cuda.empty_cache()
    print("MULTIPOS DONE", flush=True)


if __name__ == "__main__":
    main()
