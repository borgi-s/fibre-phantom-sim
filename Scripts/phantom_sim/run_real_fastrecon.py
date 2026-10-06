"""Fast solvers (GPU CGLS / FISTA, super-sampling 1) on the REAL 260703 glass-fibre data.

Single capture, position 0 ("Zpos1"), exactly the exp8 pipeline (run_plenoptic_dose):
same loader, flat-field + -log, geometry, volume (650 x 650 x 800 -> array (800, 650, 650),
dim 0 = beam/fibre axis), tvz 5e3 and clamp [-1e-5, 100]. Only the solver and the
projector super-sampling change. Nothing is re-run with ASTRA+Adam: the reference is the
existing exp8 full-dose recon (dose_f1_full.pt, Adam lr 2e-4, 200 it, super-sampling 2).

Per solver it writes <out>/<solver>/: hist.json (corr_all / corr_fibre vs the reference per
logged iteration, solve time), slices.npz (the paper views), and a comparison figure
<out>/views.png with the paper-figure display: XY z=400 (good), XY z=250 (cross-talk),
XZ y=420 cropped [100:-100, 100:-100], each .rot90(2).flip(1), inferno, x*400+5e-3 in [0,1].

Solvers: cgls (unregularised, n_iter is the stopping rule), fista (same objective as the
Adam loop), adam (the exp8 loop itself at --super-sampling, isolates the projector effect).
"""
import argparse
import json
import os
import time

import numpy as np

# matplotlib BEFORE torch: torch's pip wheel otherwise loads the system libstdc++ first and
# matplotlib's C extension then fails with CXXABI_1.3.15 not found (DTU HPC conda envs).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VIEWS = {"XY z=400": ("xy", 400), "XY z=250": ("xy", 250), "XZ y=420": ("xz", 420)}


def paper_view(vol, kind, idx):
    """Paper-figure orientation: torch .rot90(2).flip(1) == np.flip(np.rot90(a, 2), 1)."""
    a = vol[idx] if kind == "xy" else vol[:, idx, :]
    a = np.flip(np.rot90(a, 2), 1)
    if kind == "xz":
        a = a[100:-100, 100:-100]
    return np.ascontiguousarray(a)


def display(a):
    return np.clip(a * (1.0 / 2.5e-3) + 5e-3, 0.0, 1.0)


def load_pt_volume(path):
    import torch
    obj = torch.load(path, map_location="cpu")
    t = obj["tensor"] if isinstance(obj, dict) else obj
    return t.numpy().astype(np.float32, copy=False)


def build_projector(super_sampling):
    """build_position0_geometry, with the super-sampling exposed (it hardcodes 2)."""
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
        vol_recon_size=d.CT_vol_size, src_vu_pix=src, det_vu_pix=det, vol_z0_pix=sod,
        detector_z=sdd, pixel_size_x=d.pixel_size_x, pixel_size_y=d.pixel_size_y,
        sinogram_size=[256, 256, det.shape[-1]], super_sampling=super_sampling,
        vol_z_offset_pix=d.vol_z_offset_pix)
    return pid


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--ref", required=True, help="exp8 dose_f1_full.pt (Adam ss2 reference)")
    p.add_argument("--paper-ref", default=None,
                   help="optional delivered recon (260703_glassfiber_Zpos1_tvz5e3_*.pt), shown only")
    p.add_argument("--solvers", nargs="+", default=["cgls", "fista"],
                   choices=["cgls", "fista", "adam"])
    p.add_argument("--super-sampling", type=int, default=1)
    p.add_argument("--n-iter-cgls", type=int, default=40)
    p.add_argument("--n-iter-fista", type=int, default=150)
    p.add_argument("--n-iter-adam", type=int, default=200)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--adam-ss2-timing-iters", type=int, default=10,
                   help="time this many iterations of the exp8 Adam loop at super-sampling 2 on THIS "
                        "card (same-hardware s/it baseline; 0 = skip). No recon is kept.")
    p.add_argument("--smoke", action="store_true", help="3 iterations per solver")
    args = p.parse_args(argv)

    import torch
    import phantom_sim.run_plenoptic_dose as d
    from phantom_sim.reconstruct import reconstruct_cgls, reconstruct_fista, new_history, update_history

    os.makedirs(args.out, exist_ok=True)
    torch.cuda.set_device(0)

    # ---- reference first (fails fast on a wrong path), fibre mask as in exp8 ------------
    ref = load_pt_volume(args.ref)
    fmask = ref > 0.5 * np.percentile(ref, 99)
    print(f"reference {args.ref}: shape {ref.shape}, fibre voxels {int(fmask.sum())}", flush=True)
    ref_views = {k: paper_view(ref, *v) for k, v in VIEWS.items()}
    paper_views = None
    if args.paper_ref:
        pr = load_pt_volume(args.paper_ref)
        paper_views = {k: paper_view(pr, *v) for k, v in VIEWS.items()}
        del pr

    # ---- data: exactly the exp8 loading path ------------------------------------------
    t0 = time.time()
    img_dir = d._find_img_dir(d.DATA_ROOT, d.DATASET, d.PATTERN)
    log_dir = os.path.join(img_dir, "ADVACAM_LOG")
    if not os.path.isdir(log_dir):
        log_dir = img_dir
    scans, flats, dead, unique_xs, _, _ = d.load_plenoptic_with_flats(img_dir, log_dir, d.PATTERN)
    xs0 = unique_xs[0]
    sino = d.normalize_to_sinogram(scans[xs0], flats[xs0], dead).cuda()
    del scans, flats
    print(f"data loaded in {time.time() - t0:.0f} s: sinogram {tuple(sino.shape)}", flush=True)

    timing = {}
    if args.adam_ss2_timing_iters > 0:
        n_t = 2 if args.smoke else args.adam_ss2_timing_iters
        pid2 = build_projector(2)
        A2 = d.XrayOperator(pid2)
        torch.cuda.synchronize()
        t1 = time.time()
        d.reconstruct(A2, sino, n_t)
        torch.cuda.synchronize()
        timing["adam_ss2_s_per_it_this_card"] = (time.time() - t1) / n_t
        print(f"timing: exp8 Adam ss2 = {timing['adam_ss2_s_per_it_this_card']:.2f} s/it on this card "
              f"({n_t} it) -> 200 it = {200 * timing['adam_ss2_s_per_it_this_card'] / 60:.1f} min",
              flush=True)
        import astra
        astra.projector3d.delete(pid2)
        del A2
        torch.cuda.empty_cache()

    pid = build_projector(args.super_sampling)
    A = d.XrayOperator(pid)
    assert tuple(A.vol_shape) == ref.shape, (A.vol_shape, ref.shape)
    tvz = float(d.tvz_alpha)

    # Pearson in z-chunks with float64 sums on the CPU: no GPU memory (the cards are shared)
    # and no 5 GB float64 copy that np.corrcoef on 338M voxels would make.
    def pearson_chunked(x, mask=None, step=40):
        n = 0
        acc = np.zeros(5)
        for z0 in range(0, x.shape[0], step):
            a = x[z0:z0 + step].astype(np.float64)
            b = ref[z0:z0 + step].astype(np.float64)
            if mask is not None:
                m = mask[z0:z0 + step]
                a, b = a[m], b[m]
            n += a.size
            acc += (a.sum(), b.sum(), (a * a).sum(), (b * b).sum(), (a * b).sum())
        sx, sy, sxx, syy, sxy = acc
        cov = sxy - sx * sy / n
        return float(cov / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n)))

    def metric_for(name):
        def corr(x):
            extra[name].append({"corr_fibre": pearson_chunked(x, fmask)})
            return pearson_chunked(x)
        return corr

    extra = {}
    results = {}
    for name in args.solvers:
        n_iter = 3 if args.smoke else getattr(args, f"n_iter_{name}")
        extra[name] = []
        print(f"=== {name}: {n_iter} iterations, super-sampling {args.super_sampling} ===", flush=True)
        torch.cuda.synchronize()
        if name == "cgls":
            x, hist = reconstruct_cgls(A, sino, n_iter=n_iter, log_every=args.log_every,
                                       metric_fn=metric_for(name))
        elif name == "fista":
            x, hist = reconstruct_fista(A, sino, n_iter=n_iter, tv_weights=(tvz, 0.0, 0.0),
                                        lower_clamp=-1e-5, upper_clamp=100.0,
                                        log_every=args.log_every, metric_fn=metric_for(name))
        else:  # the exp8 Adam loop itself (prints per iteration), timed end to end
            t1 = time.time()
            xt, _ = d.reconstruct(A, sino, n_iter)
            hist = new_history()
            x = xt.cpu().numpy()
            update_history(hist, n_iter - 1, time.time() - t1, float("nan"), float("nan"), None,
                           metric_for(name)(x))
        hist["corr_fibre"] = [e["corr_fibre"] for e in extra[name]]
        out = os.path.join(args.out, name)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "hist.json"), "w", encoding="utf-8") as f:
            json.dump(hist, f)
        views = {k: paper_view(x, *v) for k, v in VIEWS.items()}
        np.savez(os.path.join(out, "slices.npz"), **{k.replace(" ", "_").replace("=", ""): v
                                                    for k, v in views.items()})
        results[name] = {"views": views, "n_iter": n_iter, "time_s": hist["time"][-1],
                         "corr_all": hist["corr"][-1], "corr_fibre": hist["corr_fibre"][-1],
                         "best_corr_all": max(hist["corr"]),
                         "best_iter": hist["iter"][int(np.argmax(hist["corr"]))]}
        print(f"  {name}: {hist['time'][-1]:.0f} s solve, corr_all {hist['corr'][-1]:.4f} "
              f"(best {results[name]['best_corr_all']:.4f} at it {results[name]['best_iter']}), "
              f"corr_fibre {hist['corr_fibre'][-1]:.4f}", flush=True)
        del x
        torch.cuda.empty_cache()

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"super_sampling": args.super_sampling, "ref": args.ref, **timing,
                   "reference_note": "exp8 Adam lr 2e-4, 200 it, ss2, ~4.6 s/it on A100 80GB",
                   "solvers": {k: {kk: vv for kk, vv in v.items() if kk != "views"}
                               for k, v in results.items()}}, f, indent=2)

    # ---- figure: rows = recon, cols = paper views --------------------------------------
    rows = [("exp8 Adam ss2 (reference)", ref_views)]
    if paper_views:
        rows.append(("delivered Zpos1 tvz5e3", paper_views))
    rows += [(f"{k} ss{args.super_sampling}, {v['n_iter']} it, {v['time_s']:.0f} s, "
              f"corr {v['corr_all']:.3f}", v["views"]) for k, v in results.items()]
    fig, axs = plt.subplots(len(rows), 3, figsize=(12, 3.6 * len(rows)), squeeze=False)
    for r, (label, views) in enumerate(rows):
        for c, (vname, img) in enumerate(views.items()):
            ax = axs[r, c]
            ax.imshow(display(img), cmap="inferno", vmin=0, vmax=1, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(vname)
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "views.png"), dpi=90)
    print(f"Saved {args.out}/views.png and summary.json", flush=True)


if __name__ == "__main__":
    main()
