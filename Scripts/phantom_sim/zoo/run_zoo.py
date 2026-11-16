"""Reconstruction zoo harness: run ONE queue item (method + params) on the cached 260703 problem.

usage: python -m phantom_sim.zoo.run_zoo --item <item.json> --cache <cache dir> --out <results root> [--smoke]

item.json: {"name": "<unique run name>", "method": "<module in phantom_sim.zoo.methods>", "params": {...},
            "planes": [0, 1, 2, 3] (default), "ss": 1 (projector super-sampling, default), "save_volume": false,
            "e_vox": [...] / "rot_deg": [...] (per-plane geometry override, optional),
            "correct_from": "<method>/<run>" (optional; relative to --out: take e_vox / rot_deg / per-projection
                            shifts from that run's metrics.json info and run this method on the corrected problem)}

A method module defines  run(P, params, smoke) -> dict(x=<GPU volume (800, 650, 650)>, info={...}, history={...})
where P is a zoo.problem.Problem. smoke=True must finish in < 1 min (a handful of iterations).
Outputs in <out>/<method>/<name>/: metrics.json (params, wall time, peak GPU memory, CT-referenced statistics,
method info/history), views.npz (paper views, XY depth series, 320 um zoom crops), optional volume.npy (float16).
"""
import argparse
import importlib
import json
import time
import traceback
from pathlib import Path

import numpy as np

import matplotlib  # before torch (CXXABI on DTU HPC conda envs)

matplotlib.use("Agg")

from phantom_sim.realstats import volume_stats  # noqa: E402  (scipy before torch)
from phantom_sim.run_real_fastrecon import paper_view  # noqa: E402

ZST = list(range(75, 476, 50))
VIEWS = {"XY z=400": ("xy", 400), "XY z=250": ("xy", 250), "XZ y=420": ("xz", 420)}
VIEWS |= {f"XY z={z}": ("xy", z) for z in (100, 200, 300, 500)}


def views_of(vol):
    out = {k: paper_view(vol, *v).astype(np.float32) for k, v in VIEWS.items()}
    for k in ("XY z=400", "XY z=250"):
        a = out[k]
        cy, cx = a.shape[0] // 2, a.shape[1] // 2
        out[f"zoom {k}"] = np.ascontiguousarray(a[cy - 80:cy + 80, cx - 80:cx + 80])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    import torch
    from phantom_sim.zoo.problem import Problem

    item = json.load(open(a.item, encoding="utf-8"))
    smoke = a.smoke or bool(item.get("smoke", False))
    rd = Path(a.out) / item["method"] / (item["name"] + ("_smoke" if smoke else ""))
    rd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P = Problem(a.cache, planes=item.get("planes", [0, 1, 2, 3]), ss=int(item.get("ss", 1)),
                e_vox=item.get("e_vox"), rot_deg=item.get("rot_deg"))
    corr = None
    if item.get("correct_from"):
        cf = Path(item["correct_from"])
        cf = (cf if cf.is_absolute() else Path(a.out) / cf) / "metrics.json"
        info = json.load(open(cf, encoding="utf-8"))["info"]
        P.apply_correction(info)
        corr = {"from": str(cf), "e_vox": list(P.e_vox), "rot_deg": list(P.rot_deg),
                "shifts": P.shifts is not None}
        print(f"corrected from {cf}: e_vox {P.e_vox}, rot {P.rot_deg}, shifts {corr['shifts']}", flush=True)
    t_load = time.time() - t0
    mod = importlib.import_module(f"phantom_sim.zoo.methods.{item['method']}")
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    try:
        res = mod.run(P, dict(item.get("params", {})), smoke)
    except Exception:
        (rd / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    torch.cuda.synchronize()
    wall = time.time() - t1
    x = res["x"].detach().float()
    xn = x.cpu().numpy()
    del x
    finite = bool(np.isfinite(xn).all())
    st = volume_stats(np.nan_to_num(xn), ZST)
    np.savez_compressed(rd / "views.npz", **views_of(np.nan_to_num(xn)))
    if item.get("save_volume"):
        np.save(rd / "volume.npy", xn.astype(np.float16))
    m = {"item": item, "smoke": smoke, "wall_s": wall, "load_s": t_load,
         "peak_gpu_gb": torch.cuda.max_memory_allocated() / 2**30, "finite": finite, "stats": st,
         "value_range": [float(np.nanmin(xn)), float(np.nanmax(xn))], "correction": corr,
         "info": res.get("info", {}), "history": res.get("history", {})}
    json.dump(m, open(rd / "metrics.json", "w", encoding="utf-8"), indent=1, default=float)
    print(f"ZOO DONE {item['method']}/{item['name']} {wall:.0f} s, peak {m['peak_gpu_gb']:.1f} GB, "
          f"void {100 * st['void_frac']:.1f}% ff {st['fibre_frac']:.2f} finite={finite}", flush=True)
    P.A.delete()


if __name__ == "__main__":
    main()
