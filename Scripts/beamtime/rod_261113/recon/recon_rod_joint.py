"""Joint reconstruction of the four run-3 volumes (V0..V3 = the same bar stepped 3.71 mm along the beam).

Bar frame: Z = distance from the upstream end face (mm), X = lab z, Y = lab y (as the single-volume driver).
Volume k sees the bar with its in-focus plane at Z_k = -d_up_k (V0 16.63, V1 12.92, V2 9.21, V3 5.50 mm);
its cone_vec vectors are those of the single-volume driver shifted by -d_up_k along Z.
Unknowns, all relative to the bar mean (deviation u; the bar mean itself is in g):
  * four fine slabs (5 um, 1.2 mm deep) centred on Z_k, each seen by all four volumes (ASTRA cuda3d);
  * free thin planes (5 um x dz) over the rest of the bar, shared by all volumes (matched PlaneStack);
  * a smooth per-view background per volume (g x g grid).
Data per volume k: r_k = (b_k - g_k(L_tot,k)) / dref_k, D_k = g_k'(L_tot,k) / dref_k, L_tot from that volume's own
bar outline (mask from its single-volume run) extruded over the bar, wall-sensitive rays dropped, per-view shifts
from its single-volume run. Solve min mean_k,rays (D (sum of block projections) + B - r)^2 + beam-axis smoothing
+ ridge on the slabs, CG.
Outputs in --out/<run>/: slab_V?.npy (float16, 1 + u), planes.npy (float16), bg.npy, summary.json, slices.npz.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

import matplotlib  # before torch

matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recon_rod261113 import load_b, PlaneStack, fit_g, g_eval  # noqa: E402

PX, DET = 0.055, 256
VOL = {"V0": (120.0, 0.99849), "V1": (90.0, 0.99737), "V2": (90.0, 1.00008), "V3": (90.0, 1.00213)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--prev", required=True, help="results dir holding the single-volume runs (masks, shifts)")
    p.add_argument("--prev-runs", default="V0_r9_pl5_f10,V1_r9_best,V2_r9_best,V3_r9_best")
    p.add_argument("--out", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--vols", default="V0,V1,V2,V3")
    p.add_argument("--d-up", default="-16.63,-12.92,-9.21,-5.50")
    p.add_argument("--bar-len-mm", type=float, default=30.0)
    p.add_argument("--sdd", type=float, default=1124.46)
    p.add_argument("--mag", type=float, default=9.5)
    p.add_argument("--vox-um", type=float, default=5.0)
    p.add_argument("--slab-mm", type=float, default=1.2)
    p.add_argument("--plane-dz-mm", type=float, default=0.10)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--wz-real", type=float, default=2e7)
    p.add_argument("--ridge", type=float, default=0.03)
    p.add_argument("--bg-grid", type=int, default=17)
    p.add_argument("--wall-max-mm", type=float, default=1.0)
    p.add_argument("--wall-tol-um", type=float, default=10.0)
    p.add_argument("--n-iter", type=int, default=600)
    p.add_argument("--support-dil-um", type=float, default=30.0)
    p.add_argument("--view-parity", type=int, default=-1, help="0/1: use only checkerboard half of the views")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)

    import torch
    import torch.nn.functional as Fnn
    from phantom_sim.run_plenoptic_longrod import (cone_vectors_mm, make_op, VolBlock, solve_cg_blocks,
                                                   calibrate_adjoint, wz_mm, core_stats)

    out = os.path.join(a.out, a.run)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    def log(m):
        print(f"[{a.run}] {m}", flush=True)

    vols = a.vols.split(",")
    dups = [float(v) for v in a.d_up.split(",")]
    prevs = a.prev_runs.split(",")
    if a.smoke:
        a.n_iter = 3
    vox = a.vox_um / 1000.0
    n_lat = int(round(1.7 / vox / 2)) * 2
    nzs = int(round(a.slab_mm / vox))
    Zf = [-d for d in dups]  # focal plane of each volume in the bar frame
    slab_lo = [z - nzs * vox / 2 for z in Zf]
    # thin planes over the bar outside every slab
    zc = np.arange(a.plane_dz_mm / 2, a.bar_len_mm, a.plane_dz_mm)
    inside = np.zeros(zc.size, bool)
    for lo in slab_lo:
        inside |= (zc > lo - a.plane_dz_mm / 2) & (zc < lo + nzs * vox + a.plane_dz_mm / 2)
    zc = zc[~inside]
    if a.smoke:
        zc = zc[::10]
    log(f"slabs at Z {np.round(Zf, 2).tolist()} ({nzs} x {n_lat}^2 at {a.vox_um} um), {zc.size} planes of "
        f"{a.plane_dz_mm} mm")

    geo = np.array([[2.0 * (iy - 10), 2.0 * (iz - 10), 19.0 * (iy - 10), 19.0 * (iz - 10)]
                    for iz in range(21) for iy in range(21)], np.float64)
    nv = geo.shape[0]
    V = []  # per volume: dict
    for k, (v, du, pr) in enumerate(zip(vols, dups, prevs)):
        exp, gf = VOL[v]
        b_np, _ = load_b(a.data, v, exp, gf, "badpix.npy")
        vec = cone_vectors_mm(geo, a.sdd, a.mag, PX)
        sh = np.load(os.path.join(a.prev, pr, "shifts_total.npy"))
        vec[:, 3] -= sh[:, 1] * PX
        vec[:, 4] -= sh[:, 0] * PX
        vec[:, 2] -= du  # source Z in the bar frame
        vec[:, 5] -= du  # detector centre Z
        S = np.load(os.path.join(a.prev, pr, "mask_pass2.npy")).astype(np.float32)
        V.append({"name": v, "b": torch.tensor(b_np, device="cuda"), "vec": vec, "S": S})
        del b_np
    log(f"data loaded, {len(V)} volumes x {nv} views")

    # operators: slab j seen by volume k, planes seen by volume k, a dense plane stack for path lengths
    for Vk in V:
        Vk["A"] = []
        for lo in slab_lo:
            A = make_op(Vk["vec"], (nzs, n_lat, n_lat), (vox, vox, vox), lo, DET)
            Vk["A"].append((A, calibrate_adjoint(A)))
        Vk["P"] = PlaneStack(Vk["vec"], zc, a.plane_dz_mm, n_lat, vox, DET)
        zfull = np.arange(0.05, a.bar_len_mm, 0.1)
        Vk["Pfull"] = PlaneStack(Vk["vec"], zfull, 0.1, n_lat, vox, DET)
    log(f"operators ready in {time.time() - t0:.0f} s; adjoint ratios "
        f"{[[round(c, 4) for _, c in Vk['A']] for Vk in V]}")

    rng = np.random.default_rng(0)

    def path_tot(Vk, S):
        x = torch.tensor(S, device="cuda")[None].expand(len(Vk["Pfull"].z), -1, -1).contiguous()
        return Vk["Pfull"](x)

    for Vk in V:  # per-volume data model
        Lt = path_tot(Vk, Vk["S"])
        pg, gi = fit_g(Vk["b"].cpu().numpy(), Lt.cpu().numpy(), a.K, 400_000, rng)
        g, dg = g_eval(pg, a.K, Lt)
        thru = Lt > 3.0
        dref = float(torch.median(dg[thru]))
        D = dg / dref
        r = (Vk["b"] - g) / dref
        it_ = max(1, int(round(a.wall_tol_um / a.vox_um)))
        Le = path_tot(Vk, ndi.binary_erosion(Vk["S"] > 0.5, iterations=it_).astype(np.float32))
        Ld = path_tot(Vk, ndi.binary_dilation(Vk["S"] > 0.5, iterations=it_).astype(np.float32))
        W = ((Ld - Le) < a.wall_max_mm).float()
        if a.view_parity >= 0:  # split-half test: keep views with (iz + iy) % 2 == parity (checkerboard)
            keep = torch.tensor([float(((q // 21) + (q % 21)) % 2 == a.view_parity) for q in range(nv)],
                                device="cuda")
            W.mul_(keep[None, :, None])
        D.mul_(W)
        r.mul_(W)
        Vk.update(D=D, r=r, M=W, g=gi, dref=dref)
        log(f"{Vk['name']}: g w {np.round(gi['w'], 3).tolist()} mu {np.round(gi['mu'], 4).tolist()}, resid mad "
            f"{gi['resid_mad']:.4f}, dref {dref:.4f}, dropped {1 - float(W.mean()):.4f}")
        del Lt, Le, Ld, g, dg, thru, Vk["b"]
    torch.cuda.empty_cache()

    # composite data vector: (rows, n_vol * nv, cols)
    r_all = torch.cat([Vk["r"] for Vk in V], dim=1)
    for Vk in V:
        del Vk["r"]
    nK = len(V)

    def cat_fwd(fn):
        return torch.cat([fn(k, Vk) for k, Vk in enumerate(V)], dim=1)

    def split(y, k):
        return y[:, k * nv:(k + 1) * nv, :]

    blocks = []
    sup = [ndi.binary_dilation(Vk["S"] > 0.5, iterations=max(1, int(round(a.support_dil_um / a.vox_um))))
           .astype(np.float32) for Vk in V]

    class SlabBlock(VolBlock):
        def __init__(self, *args, ridge=0.0, **kw):
            super().__init__(*args, **kw)
            self.ridge = float(ridge)
            self.nsup = float(self.disc.sum()) * self.shape[0]

        def penalty(self, x):
            g_, v_ = super().penalty(x)
            if self.ridge:
                gr = x * (2.0 * self.ridge / self.nsup)
                g_ = gr if g_ is None else g_.add_(gr)
                v_ = v_ + self.ridge * float(torch.sum(x * x)) / self.nsup
            return g_, v_

    for j in range(nK):
        def fwd(x, j=j):
            return cat_fwd(lambda k, Vk: Vk["A"][j][0](x).mul_(Vk["D"]))

        def adj(y, j=j):
            acc = None
            for k, Vk in enumerate(V):
                A, c = Vk["A"][j]
                t = A.T(split(y, k) * Vk["D"]).mul_(c)
                acc = t if acc is None else acc.add_(t)
            return acc
        blocks.append(SlabBlock(f"slab{j}", (nzs, n_lat, n_lat), fwd, adj, sup[j], np.ones(nzs, bool),
                                wz_mm(a.wz_real, vox), False, "cuda", ridge=a.ridge))

    def pfwd(x):
        return cat_fwd(lambda k, Vk: Vk["P"](x).mul_(Vk["D"]))

    def padj(y):
        acc = None
        for k, Vk in enumerate(V):
            t = Vk["P"].T(split(y, k) * Vk["D"])
            acc = t if acc is None else acc.add_(t)
        return acc
    psup = np.maximum.reduce(sup)
    blocks.append(VolBlock("planes", (zc.size, n_lat, n_lat), pfwd, padj, psup, np.ones(zc.size, bool), 0.0,
                           False, "cuda"))
    gg = a.bg_grid
    if gg > 0:
        Mall = torch.cat([Vk["M"] for Vk in V], dim=1)

        def bfwd(B):
            up = Fnn.interpolate(B[:, None], size=(DET, DET), mode="bilinear", align_corners=True)[:, 0]
            return up.permute(1, 0, 2).mul(Mall)

        def badj(y):
            with torch.enable_grad():
                Bv = torch.zeros((nK * nv, gg, gg), device="cuda", requires_grad=True)
                (gr,) = torch.autograd.grad(bfwd(Bv), Bv, grad_outputs=y)
            return gr
        blocks.append(VolBlock("bg", (nK * nv, gg, gg), bfwd, badj, np.ones((gg, gg), np.float32),
                               np.ones(nK * nv, bool), 0.0, False, "cuda"))
    log(f"blocks {[b_.name for b_ in blocks]}, data {tuple(r_all.shape)}, |r|^2 {float(torch.mean(r_all ** 2)):.4g}")

    t1 = time.time()
    hist_log = []

    def lg(m):
        hist_log.append(m)
        if len(hist_log) % 25 == 1:
            log(m)
    xs, info = solve_cg_blocks(blocks, r_all, a.n_iter, tol=1e-4, log=lg)
    wall = time.time() - t1
    log(f"solve: stop {info['stop_rule']} at it {info['stop_it']} in {wall:.0f} s, data loss "
        f"{info['history']['data_loss'][-1]:.4g} (start {info['history']['data_loss'][0]:.4g})")
    # per-volume data loss
    model = None
    for blk, x in zip(blocks, xs):
        f_ = blk.forward(x)
        model = f_ if model is None else model.add_(f_)
    res = model.sub_(r_all)
    per_vol = [float(torch.mean(split(res, k) ** 2)) for k in range(nK)]
    log(f"per-volume data loss {np.round(per_vol, 4).tolist()}")
    del res, model

    k0, k1 = int(0.1 * nzs), int(0.9 * nzs)
    summ = {"args": vars(a), "Z_focal": Zf, "n_planes": int(zc.size), "per_volume_data_loss": per_vol,
            "g": {Vk["name"]: Vk["g"] for Vk in V}, "solve": {"stop": info["stop_rule"], "it": info["stop_it"],
                                                             "s": wall, "history": info["history"]}}
    for j, Vk in enumerate(V):
        x = (xs[j] + 1.0).cpu().numpy() * sup[j][None]
        np.save(os.path.join(out, f"slab_{Vk['name']}.npy"), x.astype(np.float16))
        zs_ = np.linspace(k0, k1, 5).astype(int)
        sl = {f"xy_{q}": x[q] for q in zs_}
        sl["xz_mid"] = x[:, n_lat // 2, :]
        sl["yz_mid"] = x[:, :, n_lat // 2]
        sl["mean_core"] = x[k0:k1].mean(0)
        d_rel = slab_lo[j] + (zs_ + 0.5) * vox - Zf[j]
        os.makedirs(os.path.join(out, Vk["name"]), exist_ok=True)
        np.savez_compressed(os.path.join(out, Vk["name"], "slices.npz"), zs=zs_, depth_mm=d_rel, **sl)
        np.save(os.path.join(out, Vk["name"], "mask_pass2.npy"), (Vk["S"] > 0.5).astype(np.uint8))
        ero = ndi.binary_erosion(Vk["S"] > 0.5, iterations=8)
        summ.setdefault("stats", {})[Vk["name"]] = core_stats(x[k0:k1][:, ero])
    np.save(os.path.join(out, "planes.npy"), xs[nK].cpu().numpy().astype(np.float16))
    if gg > 0:
        np.save(os.path.join(out, "bg.npy"), xs[-1].cpu().numpy().astype(np.float32))
    summ["total_s"] = time.time() - t0
    json.dump(summ, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), indent=1, default=float)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
