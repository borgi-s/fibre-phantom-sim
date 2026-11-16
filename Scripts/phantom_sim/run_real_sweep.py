"""exp11 real: fast-solver / regularisation / stopping-rule sweep on the REAL 260703 Zpos1 glass-fibre data.

Exactly the exp8 data path (run_plenoptic_dose loader, flat-field + -log, position-0 geometry, volume
(800, 650, 650), dim 0 = beam / fibre axis); recon at projector super-sampling 1. No ground truth: every
iterate is scored against the exp8 Adam ss2 recon (dose_f1_full.pt, "ref") and the delivered
Zpos1 tvz5e3 recon ("paper"), and the GT-free stopping rules of fastrecon.Monitor (estimated-noise
discrepancy, update norm, objective plateau) pick the stopping points. Per config: metrics.json
(per rule: it, time, corr_ref, corr_paper, corr_ref_fibre, GT-free Otsu separability eta) and
views.npz (the three paper views per rule). Resumable. Config keys as run_tiled_sweep, plus
lower (default -1e-5) / upper (default 100) as exp8, and init "AT" (exp8's A^T b start).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import matplotlib  # before torch (CXXABI on DTU HPC conda envs)

matplotlib.use("Agg")

from phantom_sim.run_real_fastrecon import VIEWS, paper_view, load_pt_volume, build_projector  # noqa: E402
from phantom_sim import realstats  # noqa: E402,F401  (scipy before torch: CXXABI on DTU HPC)


def auto_support(vol, thr=0.3, close=15, dil=5, sig=4.0):
    """Sample support from a first-pass recon: smoothed threshold -> z extent + closed, dilated 2D footprint
    (prism along the beam). Returns (3D float mask, (z0, z1))."""
    import torch
    from phantom_sim.fastrecon import gauss1d
    v = vol.to("cuda").float()
    for ax in range(3):
        v = gauss1d(v, sig, ax)
    lvl = float(torch.quantile(v[::4, ::4, ::4].flatten()[::5], 0.99))
    m3 = v > thr * lvl
    del v
    prof = m3.float().mean((1, 2))
    zs = torch.nonzero(prof > 0.5 * prof.max()).flatten()
    z0, z1 = max(0, int(zs.min()) - 5), min(vol.shape[0], int(zs.max()) + 6)
    m2 = (m3[z0:z1].float().mean(0) > 0.5).float()[None, None]
    pool = torch.nn.functional.max_pool2d
    m2 = pool(m2, 2 * close + 1, 1, close)            # closing: dilate ...
    m2 = 1.0 - pool(1.0 - m2, 2 * close + 1, 1, close)  # ... then erode
    m2 = pool(m2, 2 * dil + 1, 1, dil)[0, 0]          # safety margin
    sup = torch.zeros(vol.shape, device="cuda")
    sup[z0:z1] = m2
    print(f"  auto support: z {z0}..{z1} of {vol.shape[0]}, footprint {float(m2.mean()):.3f} of xy", flush=True)
    return sup, (z0, z1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--configs", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--paper-ref", required=True)
    p.add_argument("--smoke", action="store_true", help="3 iterations per config")
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args(argv)

    import torch
    import phantom_sim.run_plenoptic_dose as d
    from phantom_sim.fastrecon import Monitor, SOLVERS, noise_var_estimate, box_

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = json.load(open(args.configs, encoding="utf-8"))
    if args.only:
        configs = [c for c in configs if c["name"] in args.only]
    todo = [c for c in configs if not (out / c["name"] / "metrics.json").exists()]
    if not todo:
        print("nothing to do", flush=True)
        return

    ref = torch.tensor(load_pt_volume(args.ref), device="cuda")
    fmask = ref > 0.5 * torch.quantile(ref[::4, ::4, ::4].flatten()[::7], 0.99)
    paper = load_pt_volume(args.paper_ref)
    if not (out / "ref_views.npz").exists():
        np.savez_compressed(out / "ref_views.npz",
                            **{f"ref__{k}": paper_view(ref.cpu().numpy(), *v) for k, v in VIEWS.items()},
                            **{f"paper__{k}": paper_view(paper, *v) for k, v in VIEWS.items()})
    paper = torch.tensor(paper, device="cpu")

    t0 = time.time()
    img_dir = d._find_img_dir(d.DATA_ROOT, d.DATASET, d.PATTERN)
    log_dir = os.path.join(img_dir, "ADVACAM_LOG")
    if not os.path.isdir(log_dir):
        log_dir = img_dir
    scans, flats, dead, unique_xs, _, _ = d.load_plenoptic_with_flats(img_dir, log_dir, d.PATTERN)
    b = d.normalize_to_sinogram(scans[unique_xs[0]], flats[unique_xs[0]], dead).cuda()
    del scans, flats
    s2est, s2mad = noise_var_estimate(b)
    print(f"data {tuple(b.shape)} in {time.time() - t0:.0f} s; noise estimate {s2est:.4g} (MAD {s2mad:.4g})",
          flush=True)
    A = d.XrayOperator(build_projector(1))
    assert tuple(A.vol_shape) == tuple(ref.shape)

    def pear(x, y, mask=None, step=100):
        acc = torch.zeros(5, dtype=torch.float64, device="cuda")
        n = 0
        for z0 in range(0, x.shape[0], step):
            a = x[z0:z0 + step].to("cuda").double()
            c = y[z0:z0 + step].to("cuda").double()
            if mask is not None:
                m = mask[z0:z0 + step]
                a, c = a[m], c[m]
            n += a.numel()
            acc += torch.stack([a.sum(), c.sum(), (a * a).sum(), (c * c).sum(), (a * c).sum()])
        sx, sy, sxx, syy, sxy = acc.tolist()
        cov = sxy - sx * sy / n
        return cov / max(np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n)), 1e-300)

    def corr_fn(x):
        return pear(x, ref)

    def eta(x):  # Otsu separability on the central sample block (fibres + matrix only)
        v = x[250:650, 200:450, 200:450].to("cuda").flatten()
        m, s = float(v.mean()), float(v.std())
        lo, hi = m - 4 * s, m + 4 * s
        h = torch.histc(v.clamp(lo, hi), bins=256, min=lo, max=hi).double()
        c = (torch.arange(256, device="cuda", dtype=torch.float64) + 0.5) * (hi - lo) / 256 + lo
        w0 = torch.cumsum(h, 0)
        w1 = w0[-1] - w0
        m0 = torch.cumsum(h * c, 0) / torch.clamp(w0, min=1)
        m1 = (torch.sum(h * c) - torch.cumsum(h * c, 0)) / torch.clamp(w1, min=1)
        bc = w0 * w1 * (m0 - m1) ** 2
        tot = float(torch.sum(h * (c - torch.sum(h * c) / w0[-1]) ** 2)) * float(w0[-1])
        return float(bc.max()) / max(tot, 1e-30)

    sup_cache = {}
    from phantom_sim.realstats import volume_stats
    ZST = list(range(75, 476, 50))  # statistics slices (inside the 1 mm sample depth)
    if not (out / "ref_stats.json").exists():
        rs = {"exp8_ref": volume_stats(ref.cpu().numpy(), ZST), "delivered_paper": volume_stats(paper.numpy(), ZST)}
        json.dump(rs, open(out / "ref_stats.json", "w", encoding="utf-8"), indent=1)

    for c in todo:
        name = c["name"]
        solver = c.get("solver", "fista")
        x0 = None
        if c.get("init") == "AT":
            with torch.no_grad():
                x0 = A.T(b)
        mon = Monitor(corr_fn, sigma2=0.0, sigma2_est=s2est, taus=(0.9, 1.0, 1.1, 1.25, 1.5), dx_tols=(3e-3, 1e-3),
                      obj_tols=(1e-3, 1e-4), snap_cpu=True, keep_oracle=False, snap_its=c.get("snap_its"))
        kw = dict(n_iter=3 if args.smoke else int(c.get("n_iter", 200)), w=tuple(c.get("w", (0.0, 0.0, 0.0))),
                  huber=c.get("huber"), lower=c.get("lower", -1e-5), upper=c.get("upper", 100.0),
                  lr=c.get("lr", 2e-4), restart=c.get("restart", True), x0=x0,
                  patience=c.get("patience", 5), cooldown=c.get("cooldown", 5),
                  stop_when_done=c.get("stop_when_done", solver != "adam"))
        support, zr = None, None
        if c.get("support"):
            sc = c["support"]
            key = json.dumps(sc, sort_keys=True)
            if key not in sup_cache:
                sup_cache[key] = auto_support(ref, **sc)
            support, (z0s, z1s) = sup_cache[key]
            if c.get("tv_zr"):
                zr = (z0s, z1s)
            if solver != "cg":  # projected solvers: support as a box (0 outside)
                kw["lower"] = support * kw["lower"] if isinstance(kw["lower"], float) else kw["lower"]
                if c.get("resin_floor") is not None:  # no voids inside the sample (CT shows none)
                    kw["lower"] = support * float(c["resin_floor"])
                kw["upper"] = support * kw["upper"]
        kw.update(zr=zr, support=support)
        print(f"=== {name}: {json.dumps({k: v for k, v in c.items() if k != 'name'})}", flush=True)
        t1 = time.time()
        if c.get("pre_cg"):  # warm start: n CG iterations on the quadratic part, boxed, then the main solver
            pm = Monitor(corr_fn, snap_cpu=True, keep_oracle=False)
            xpre = SOLVERS["cg"](A, b, pm, n_iter=int(c["pre_cg"]), w=tuple(c.get("pre_w", kw["w"])),
                                 stop_when_done=False, zr=zr, support=support)
            kw["x0"] = box_(xpre, kw["lower"], kw["upper"])
            del pm
            mon.t_offset = time.time() - t1
            mon.t0 = time.time()
        SOLVERS[solver](A, b, mon, **kw)
        wall = time.time() - t1
        res = {"config": c, "sigma2_est": s2est, "sigma2_mad": s2mad, "wall_s": wall, "rules": {},
               "history": mon.hist}
        views = {}
        if support is not None:
            sn = support.cpu().numpy()
            for k, v in VIEWS.items():
                views[f"support__{k}"] = paper_view(sn, *v).astype(np.float32)
        for rule, info in mon.fired.items():
            x = mon.snaps[rule]
            res["rules"][rule] = info | {"corr_ref": pear(x, ref), "corr_paper": pear(x, paper),
                                         "corr_ref_fibre": pear(x, ref, fmask), "eta": eta(x),
                                         "stats": volume_stats(x.numpy() if hasattr(x, "numpy") else x, ZST)}
            xn = x.numpy()
            for k, v in VIEWS.items():
                views[f"{rule}__{k}"] = paper_view(xn, *v).astype(np.float32)
        sub = out / name
        sub.mkdir(exist_ok=True)
        np.savez_compressed(sub / "views.npz", **views)
        with open(sub / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(f"  {wall:.0f} s | " + "  ".join(f"{k}:it{v['it']} ref{v['corr_ref']:.3f} pap{v['corr_paper']:.3f} "
                                              f"eta{v['eta']:.3f}" for k, v in res["rules"].items()), flush=True)
        del mon
        torch.cuda.empty_cache()
    print("REAL SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
