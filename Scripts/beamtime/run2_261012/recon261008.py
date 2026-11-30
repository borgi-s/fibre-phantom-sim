"""Reconstruct the 261008 beamtime scan (glass cube, M 22.8, 2x2 tiles) with the fast CG recipe.

Geometry is built directly from the logged motor positions, in the sample frame:
  lab x = beam (source at x = 0), lab y = ys/yd direction, lab z = zs/zd direction.
  Cube centre sits on the beam at x = SOD = SDD / M when ys = ys_c, zs = zs_c.
  Detector rows run along +y and columns along +z (checked by tile-to-tile registration:
  moving the sample +ys moves the image content +rows, +zs moves it +columns).
ASTRA axes: X = lab z (array dim 2), Y = lab y (array dim 1), Z = beam (array dim 0).

Recipe (exp11/exp12 "CG + fixes"): squared-L2 smoothing along the beam only (weight wz),
CG on the normal equations; pass 1 without support gives the sample outline, pass 2
restricts unknowns to that outline and switches the beam-axis penalty off across the
entry / exit faces. Stopping: objective plateau 1e-4 (cap n_iter).

Flats: 'raw' = the measured 30 s flat per grid position (scaled to the exposure);
'model' = noise-free version: pixel gain (from all 441 flats) x smoothed per-position
illumination. Each tile's flats are rescaled by its own centre flat (drift < 0.6%).

Outputs in --out/<run>/: summary.json, slices.npz, vol_ds2.npy (float16, 2x binned),
and recon.npy (float16, full) if --save-full.
"""
import argparse
import json
import os
import time

import numpy as np
from scipy import ndimage as ndi

import matplotlib  # before torch (CXXABI on DTU HPC conda envs)

matplotlib.use("Agg")

YS_C, ZS_C = 0.85, -3.7
PX = 0.055  # mm
CFLAT = {"flatsdone": 3201.0, 1: 3202.0, 2: 3208.0, 3: 3216.0, 4: 3221.0}  # centre-flat medians


def model_flats(F, sigma=8.0):
    G = F.sum(axis=(0, 1)).astype(np.float64)
    G /= np.median(G)
    G = np.clip(G, 0.2, 5.0)
    out = np.empty(F.shape, np.float32)
    for iz in range(21):
        for iy in range(21):
            out[iz, iy] = G * ndi.gaussian_filter(F[iz, iy] / G, sigma, mode="nearest")
    return out


FLAT_EXP = 30.0  # s, flat-grid exposure (runs 1, 2, 261020); carbon run: --flat-exp 60


def load_sinogram(data, tiles, exp, flat_kind, badpix="badpix.npy"):
    F = np.load(f"{data}/flats.npy").astype(np.float32)
    bad = np.load(f"{data}/{badpix}")
    if flat_kind == "model":
        F = model_flats(F)
    mot = np.load(f"{data}/motors.npz")
    projs, geo = [], []
    for t in tiles:
        P = np.load(f"{data}/proj_Proj_T{t}_e{exp:02d}.npy")
        scale = (exp / FLAT_EXP) * CFLAT[t] / CFLAT["flatsdone"]
        for iz in range(21):
            for iy in range(21):
                I0 = F[iz, iy] * scale
                a = -np.log(np.clip(P[iz, iy].astype(np.float32) / np.clip(I0, 0.1, None), 1e-3, None))
                a[bad] = (ndi.gaussian_filter(np.where(bad, 0, a), 1.5) / np.maximum(ndi.gaussian_filter((~bad).astype(np.float32), 1.5), 1e-6))[bad]  # fill from good neighbours (bad clusters up to 7 px)
                projs.append(a)
                geo.append([mot[f"T{t}_e{exp:02d}_{k}"][iz, iy] for k in ("ys", "zs", "yd", "zd")])
    b = np.stack(projs, axis=1)  # (rows, n_proj, cols)
    return b.astype(np.float32), np.array(geo)


def cone_vectors(geo, sdd, mag, vox_mm, depth_off_mm):
    sod = sdd / mag
    n = len(geo)
    v = np.zeros((n, 12))
    sy = geo[:, 0] - YS_C
    sz = geo[:, 1] - ZS_C
    yd, zd = geo[:, 2], geo[:, 3]
    # source (lab x=0, y=0, z=0) in the sample frame, volume centre at lab x = sod + depth_off
    v[:, 0] = -sz
    v[:, 1] = -sy
    v[:, 2] = -(sod + depth_off_mm)
    v[:, 3] = zd - sz
    v[:, 4] = yd - sy
    v[:, 5] = sdd - sod - depth_off_mm
    v[:, 6] = PX  # u: detector column step, along lab z (ASTRA X)
    v[:, 10] = PX  # v: detector row step, along lab y (ASTRA Y)
    return v / vox_mm


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--exp", type=int, default=30)
    p.add_argument("--tiles", default="1,2,3,4")
    p.add_argument("--flat", choices=["raw", "model"], default="raw")
    p.add_argument("--sdd", type=float, default=1124.46)
    p.add_argument("--mag", type=float, default=22.8)
    p.add_argument("--vox-um", type=float, default=2.0)
    p.add_argument("--shape", default="650,600,600", help="beam, y, z voxels")
    p.add_argument("--depth-off-mm", type=float, default=-0.066)
    p.add_argument("--wz", type=float, default=None, help="absolute beam-axis weight")
    p.add_argument("--wz-per-s2", type=float, default=None, help="wz = this x estimated noise variance")
    p.add_argument("--n-iter", type=int, default=150)
    p.add_argument("--n-iter-pass1", type=int, default=40)
    p.add_argument("--support", default=None, help="reuse support .npz from an earlier run")
    p.add_argument("--save-full", action="store_true")
    p.add_argument("--badpix", default="badpix.npy", help="badpix_proj.npy adds pixels that only fail with the sample in")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--ys-c", type=float, default=YS_C, help="commanded cube centre ys (run 2: 0.70)")
    p.add_argument("--cflat-json", default=None, help="centre-flat medians {flatsdone, 1..4} for this run")
    p.add_argument("--zs-c", type=float, default=ZS_C, help="commanded centre zs (runs 1, 2, 261020: -3.7; carbon: 0.167)")
    p.add_argument("--flat-exp", type=float, default=FLAT_EXP, help="flat-grid exposure in s (carbon run: 60)")
    a = p.parse_args(argv)
    globals()["YS_C"] = a.ys_c
    globals()["ZS_C"] = a.zs_c
    globals()["FLAT_EXP"] = a.flat_exp
    if a.cflat_json:
        CFLAT.update({(int(k) if k.isdigit() else k): float(v) for k, v in json.load(open(a.cflat_json, encoding="utf-8")).items()})

    import torch
    from phantom_sim.geometry import XrayOperator
    from phantom_sim.fastrecon import Monitor, solve_cg, noise_var_estimate
    from phantom_sim.run_real_sweep import auto_support
    import astra

    out = os.path.join(a.out, a.run)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    tiles = [int(t) for t in a.tiles.split(",")]
    b_np, geo = load_sinogram(a.data, tiles, a.exp, a.flat, a.badpix)
    b = torch.tensor(b_np, device="cuda")
    del b_np
    s2, s2mad = noise_var_estimate(b)
    wz = a.wz if a.wz is not None else a.wz_per_s2 * s2
    print(f"[{a.run}] data {tuple(b.shape)} in {time.time() - t0:.0f} s, noise var {s2:.4g}, wz {wz:.4g}", flush=True)

    nz, ny, nx = (int(s) for s in a.shape.split(","))
    vox = a.vox_um / 1000.0
    vecs = cone_vectors(geo, a.sdd, a.mag, vox, a.depth_off_mm)
    vg = astra.create_vol_geom(ny, nx, nz)
    pg = astra.create_proj_geom("cone_vec", 256, 256, vecs)
    pid = astra.create_projector("cuda3d", pg, vg, {"VoxelSuperSampling": 1, "DetectorSuperSampling": 1})
    A = XrayOperator(pid)
    assert tuple(A.vol_shape) == (nz, ny, nx), A.vol_shape
    zero = lambda x: 0.0
    n1 = 3 if a.smoke else a.n_iter_pass1
    n2 = 3 if a.smoke else a.n_iter

    if a.support:
        z = np.load(a.support)
        sup = torch.tensor(z["support"], device="cuda").float()
        zr = (int(z["z0"]), int(z["z1"]))
    else:
        mon1 = Monitor(zero, snap_cpu=True, keep_oracle=False, dx_tols=(), obj_tols=(1e-4,))
        x1 = solve_cg(A, b, mon1, n_iter=n1, w=(wz, 0.0, 0.0), stop_when_done=False)
        sup, zr = auto_support(x1)
        np.savez_compressed(os.path.join(out, "support.npz"), support=sup.cpu().numpy().astype(np.uint8),
                            z0=zr[0], z1=zr[1])
        del x1, mon1
        torch.cuda.empty_cache()

    mon = Monitor(zero, snap_cpu=True, keep_oracle=False, dx_tols=(), obj_tols=(1e-4,))
    t1 = time.time()
    x = solve_cg(A, b, mon, n_iter=n2, w=(wz, 0.0, 0.0), zr=zr, support=sup, stop_when_done=True)
    wall = time.time() - t1
    rule = "obj_0.0001" if "obj_0.0001" in mon.fired else "final"
    xr = mon.snaps[rule].numpy() if rule in mon.snaps else x.cpu().numpy()
    del x

    # slices and simple statistics inside the support
    z0, z1 = zr
    supn = sup.cpu().numpy().astype(bool)
    zs = np.linspace(z0 + 0.1 * (z1 - z0), z1 - 0.1 * (z1 - z0), 5).astype(int)
    sl = {f"xy_{k}": xr[k] for k in zs}
    sl["xz_mid"] = xr[:, ny // 2, :]
    sl["yz_mid"] = xr[:, :, nx // 2]
    np.savez_compressed(os.path.join(out, "slices.npz"), zs=zs, **sl)
    core = xr[z0 + 20:z1 - 20][supn[z0 + 20:z1 - 20]]
    hist, edges = np.histogram(core, bins=400, range=tuple(np.percentile(core, [0.1, 99.9])))
    c = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1); m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    thr = c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]
    fib, res_ = core[core > thr], core[core <= thr]
    stats = {"otsu": float(thr), "fibre_fraction": float(fib.size / core.size), "fibre_mean": float(fib.mean()),
             "resin_mean": float(res_.mean()), "resin_std": float(res_.std()),
             "cnr": float((fib.mean() - res_.mean()) / res_.std()),
             "void_like_fraction": float(np.mean(core < 0.5 * float(res_.mean()))) if res_.mean() > 0 else None}
    ds = xr[: nz // 2 * 2, : ny // 2 * 2, : nx // 2 * 2].reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean((1, 3, 5))
    np.save(os.path.join(out, "vol_ds2.npy"), ds.astype(np.float16))
    if a.save_full:
        np.save(os.path.join(out, "recon.npy"), xr.astype(np.float16))
    summ = {"args": vars(a), "noise_var": s2, "noise_var_mad": s2mad, "wz": wz, "zr": list(zr), "stop_rule": rule,
            "stop_it": mon.fired.get(rule, {}).get("it"), "solve_s": wall, "total_s": time.time() - t0,
            "stats": stats, "history": mon.hist}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1, default=float)
    print(f"[{a.run}] done: it {summ['stop_it']} in {wall:.0f} s, support z {zr}, stats {json.dumps(stats)}", flush=True)
    astra.projector3d.delete(pid)


if __name__ == "__main__":
    main()
