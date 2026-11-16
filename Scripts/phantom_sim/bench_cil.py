"""Benchmark: current ASTRA + torch-Adam solver vs CIL (FISTA / CGLS / SIRT).

Same straight-fibre phantom and plenoptic geometry as the exp4 theta=0 reference
(run_plenoptic_tilt defaults), clean data from the CURRENT projector (ASTRA cuda3d,
super-sampling 2) so every arm inverts identical measurements. Three stages, because
torch and CIL live in different conda envs:

  prepare  (torch env, e.g. try_pleno): build phantom + data, save to --work, then run
           the torch-Adam arms (super-sampling 2 = production, and 1).
  cil      (CIL env): geometry check (CIL operator vs plain ASTRA ss=1 forward
           projection, must agree to float precision), then the CIL arms.
  summary  (either env): corr-vs-time figure + time-to-corr table.

Each arm writes hist_<arm>.json (phantom_sim.reconstruct history format; "time" is
wall-clock seconds, "corr" is corr-with-GT on the unpadded object).

Smoke (tiny sizes, few iterations): add --smoke to prepare and cil.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def _sizes(args):
    if args.smoke:
        return (16, 48, 48), 3, 4, 6, 2
    return (args.nz, args.ny, args.nx), args.n_grid, args.pad_depth_vox, args.pad_transverse_vox, None


def _geometry(args, padded_shape, n_grid):
    from phantom_sim.geometry import build_plenoptic_geometry, plenoptic_grid
    v = args.voxel_um
    src, det = plenoptic_grid(args.source_range_um / v, args.det_range_um / v, n=n_grid)
    geom = build_plenoptic_geometry(src, det, (args.sod_mm * 1000.0) / v,
                                    (args.sdd_mm * 1000.0) / v,
                                    args.detector_pixel_um / v, args.detector_pixel_um / v)
    sino = [padded_shape[1], padded_shape[2], n_grid * n_grid]
    return geom, sino


def _obj_slice(meta):
    pd, pt = meta["pad_d"], meta["pad_t"]
    nz, ny, nx = meta["obj_shape"]
    return (slice(pd, pd + nz), slice(pt, pt + ny), slice(pt, pt + nx))


def _save_hist(work, arm, hist, n_iter_run):
    hist = dict(hist)
    hist["arm"] = arm
    hist["n_iter"] = n_iter_run
    with open(work / f"hist_{arm}.json", "w", encoding="utf-8") as f:
        json.dump(hist, f)
    c = hist["corr"][-1] if hist["corr"] else float("nan")
    print(f"  [{arm}] final corr {c:.4f} after {hist['time'][-1]:.1f} s")


def cmd_prepare(args):
    import torch
    from phantom_sim.geometry import (XrayOperator, delete_projector,
                                      make_plenoptic_projector)
    from phantom_sim.metrics import corr_with_gt
    from phantom_sim.phantom import make_straight_fibre_phantom
    from phantom_sim.reconstruct import reconstruct

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    (nz, ny, nx), n_grid, pad_d, pad_t, _ = _sizes(args)
    radius = 40.0 if args.smoke else args.domain_radius_um
    iters = 10 if args.smoke else args.pack_iters
    n_iter = 6 if args.smoke else args.n_iter
    log_every = 1 if args.smoke else args.log_every

    print("Packing straight phantom ...")
    obj, _ = make_straight_fibre_phantom(nz, ny, nx, args.voxel_um, radius, args.fvf,
                                         args.r_mean_um, args.mu_fibre, args.mu_matrix,
                                         iters, args.seed)
    vol = np.pad(obj, ((pad_d, pad_d), (pad_t, pad_t), (pad_t, pad_t)))
    padded = vol.shape
    geom, sino = _geometry(args, padded, n_grid)
    meta = {"obj_shape": [nz, ny, nx], "padded_shape": list(padded), "pad_d": pad_d,
            "pad_t": pad_t, "sinogram_size": sino, "n_iter": n_iter,
            "log_every": log_every, "lr": args.lr, "tv_weight": args.tv_weight,
            "smoke": bool(args.smoke)}

    pid, _ = make_plenoptic_projector(padded, geom, sinogram_size=sino, super_sampling=2)
    A = XrayOperator(pid)
    proj = A(torch.tensor(vol, device="cuda")).detach()
    np.save(work / "obj.npy", obj)
    np.save(work / "geom.npy", geom)
    np.save(work / "proj_ss2.npy", proj.cpu().numpy())
    with open(work / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  saved data: vol {padded}, proj {tuple(proj.shape)}")
    sl = _obj_slice(meta)

    def corr_metric(x):
        return corr_with_gt(np.ascontiguousarray(x[sl]), obj)

    for ss in args.torch_ss:
        if ss != 2:
            delete_projector(A.projector_id)
            pid, _ = make_plenoptic_projector(padded, geom, sinogram_size=sino,
                                              super_sampling=ss)
            A = XrayOperator(pid)
        torch.cuda.synchronize()
        _, hist = reconstruct(A, proj, n_iter=n_iter, lr=args.lr,
                              tv_weights=(args.tv_weight, 0.0, 0.0), log_every=log_every,
                              lower_clamp=0.0, plateau_scheduler=True,
                              metric_fn=corr_metric)
        _save_hist(work, f"adam_ss{ss}", hist, n_iter)
        torch.cuda.empty_cache()
    delete_projector(A.projector_id)


def _astra_fp_ss1(vol, geom, sino):
    import astra
    import astra.experimental
    from phantom_sim.geometry import make_plenoptic_projector
    pid, _ = make_plenoptic_projector(vol.shape, geom, sinogram_size=sino, super_sampling=1)
    pg = astra.projector3d.projection_geometry(pid)
    out = np.zeros(astra.geom_size(pg), dtype=np.float32)
    astra.experimental.direct_FP3D(pid, vol=np.ascontiguousarray(vol, np.float32), proj=out)
    astra.projector3d.delete(pid)
    return out


def cmd_cil(args):
    import time
    from phantom_sim.cil_backend import make_cil_geometries, make_cil_operator, reconstruct_cil
    from phantom_sim.metrics import corr_with_gt

    work = Path(args.work)
    with open(work / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    obj = np.load(work / "obj.npy")
    geom = np.load(work / "geom.npy")
    proj = np.load(work / "proj_ss2.npy")
    padded, sino = tuple(meta["padded_shape"]), meta["sinogram_size"]
    sl = _obj_slice(meta)
    ig, ag = make_cil_geometries(padded, geom, sino)
    A = make_cil_operator(ig, ag)

    # Geometry check: CIL forward projection == plain ASTRA (ss=1) forward projection.
    vol = np.zeros(padded, np.float32)
    vol[sl] = obj
    xd = ig.allocate(0.0)
    xd.fill(vol)
    fp_cil = A.direct(xd).as_array()
    fp_ref = _astra_fp_ss1(vol, geom, sino)
    rel = float(np.linalg.norm(fp_cil - fp_ref) / np.linalg.norm(fp_ref))
    rel_ss2 = float(np.linalg.norm(fp_ref - proj) / np.linalg.norm(proj))
    print(f"  geometry check: |FP_cil - FP_astra_ss1| / |FP| = {rel:.2e} (want < 1e-5)")
    print(f"  model mismatch ss1 vs ss2 data: {rel_ss2:.2e}")
    t0 = time.time()
    A.adjoint(A.direct(xd))
    t_pair = time.time() - t0
    print(f"  one CIL FP+BP pair: {t_pair:.2f} s")
    with open(work / "cil_check.json", "w", encoding="utf-8") as f:
        json.dump({"rel_fp_cil_vs_astra_ss1": rel, "rel_ss1_vs_ss2_data": rel_ss2,
                   "t_fp_bp_pair_s": t_pair}, f, indent=2)
    if rel > 1e-4:
        raise SystemExit("CIL geometry does not match the ASTRA geometry; aborting.")

    def corr_metric(x):
        return corr_with_gt(np.ascontiguousarray(x[sl]), obj)

    n_iter = meta["n_iter"] if args.n_iter_cil is None else args.n_iter_cil
    log_every = meta["log_every"] if args.smoke else args.log_every_cil
    for method in args.methods:
        _, hist = reconstruct_cil(A, ig, ag, proj, method=method, n_iter=n_iter,
                                  tv_weights=(meta["tv_weight"], 0.0, 0.0), lower=0.0,
                                  log_every=log_every, metric_fn=corr_metric)
        _save_hist(work, f"cil_{method}", hist, n_iter)


def cmd_summary(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    work = Path(args.work)
    hists = [json.load(open(p, encoding="utf-8")) for p in sorted(work.glob("hist_*.json"))]
    ref = next((h for h in hists if h["arm"] == "adam_ss2"), None)
    bar = args.corr_bar if args.corr_bar else (0.98 * max(ref["corr"]) if ref else 0.9)
    rows = []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for h in hists:
        t, c, it = np.array(h["time"]), np.array(h["corr"]), np.array(h["iter"])
        a1.plot(t / 60.0, c, label=h["arm"])
        a2.plot(it, c, label=h["arm"])
        hit = np.nonzero(c >= bar)[0]
        rows.append({"arm": h["arm"], "final_corr": float(c[-1]), "max_corr": float(c.max()),
                     "s_per_iter": float(t[-1] / max(it[-1] + 1, 1)),
                     "iter_to_bar": int(it[hit[0]]) if hit.size else None,
                     "s_to_bar": float(t[hit[0]]) if hit.size else None})
    for a, xl in ((a1, "wall-clock [min]"), (a2, "iteration")):
        a.axhline(bar, color="0.5", ls=":", lw=1)
        a.set_xlabel(xl)
        a.set_ylabel("corr with GT")
        a.legend(fontsize=8)
    fig.suptitle(f"ASTRA/Adam vs CIL, corr bar {bar:.3f}")
    fig.tight_layout()
    fig.savefig(work / "bench_cil.png", dpi=110)
    with open(work / "bench_cil_summary.json", "w", encoding="utf-8") as f:
        json.dump({"corr_bar": bar, "arms": rows}, f, indent=2)
    print(f"corr bar = {bar:.4f}")
    for r in rows:
        print("  {arm:12s} final {final_corr:.4f} max {max_corr:.4f} "
              "{s_per_iter:.2f} s/it  to-bar: it={iter_to_bar} s={s_to_bar}".format(**r))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prepare", "cil", "summary"])
    p.add_argument("--work", required=True)
    p.add_argument("--smoke", action="store_true")
    # exp4 / run_plenoptic_tilt defaults
    p.add_argument("--nz", type=int, default=256)
    p.add_argument("--ny", type=int, default=384)
    p.add_argument("--nx", type=int, default=384)
    p.add_argument("--domain-radius-um", type=float, default=120.0)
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
    p.add_argument("--pad-transverse-vox", type=int, default=64)
    p.add_argument("--pad-depth-vox", type=int, default=32)
    p.add_argument("--n-iter", type=int, default=300)
    p.add_argument("--lr", type=float, default=5e-2)
    p.add_argument("--tv-weight", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--torch-ss", type=int, nargs="+", default=[2, 1])
    p.add_argument("--methods", nargs="+", default=["fista", "cgls", "sirt"])
    p.add_argument("--n-iter-cil", type=int, default=None)
    p.add_argument("--log-every-cil", type=int, default=5)
    p.add_argument("--corr-bar", type=float, default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    {"prepare": cmd_prepare, "cil": cmd_cil, "summary": cmd_summary}[args.stage](args)


if __name__ == "__main__":
    main()
