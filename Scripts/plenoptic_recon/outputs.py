"""Save the reconstruction (.pt with metadata, .meta.json, optional .npy); port of cell 87."""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime

import numpy as np

from . import __version__


def json_safe(o):
    """Convert arrays / tensors / numpy scalars (recursively) to JSON-serialisable values."""
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if hasattr(o, "detach") and hasattr(o, "tolist"):  # torch tensor
        return o.detach().cpu().tolist()
    if isinstance(o, os.PathLike):
        return str(o)
    return o


def git_commit(path=None):
    try:
        cwd = path or os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def build_metadata(cfg, data, grid, planes, clip_stats, result, img_dir):
    """All keys of notebook cell 87 (same names) plus package_version, git_commit, recipe, history."""
    g, s = cfg["geometry"], cfg["solver"]
    px = grid["recon_pixel_size"]
    nz, ny, nx = g["vol_shape"]
    diag = data.diag
    n_proj = next(iter(data.scans_by_xs.values())).shape[2]
    md = {
        "description": cfg["description"],
        "dataset": cfg["data"]["dataset"],
        "img_dir": img_dir,
        "recon_pixel_size": px,
        "grid_n": g["grid_n"],
        "n_proj_per_position": n_proj,
        "positions_xs": list(data.unique_xs),
        "positions_to_run": list(planes),
        "source_range": grid["source_range_px"] * px,
        "det_range": grid["det_range_px"] * px,
        "sources_v": grid["sources_v"],
        "sources_u": grid["sources_u"],
        "det_v": grid["det_v"],
        "det_u": grid["det_u"],
        "z_voxels_downscale": 1.0,
        "sample_source_distance": grid["sod"] * px / 1.0,
        "detector_distance": grid["sdd"] * px / 1.0,
        "CT_vol_size": [ny, nx, nz],
        "vol_z_offset_pix": g["vol_z_offset_pix"],
        "mbp_alpha": s["mbp_alpha"],
        "num_iters": s["n_iter"],
        "tvz_alpha": s["tvz"],
        "tvy_alpha": s["tvy"],
        "tvx_alpha": s["tvx"],
        "Shifts_LR": s["shifts_lr"],
        "shifts_hor": result.get("shifts_hor"),
        "shifts_vert": result.get("shifts_vert"),
        "lr": s["lr"],
        "extra_z_distance_voxels": g["extra_z_distance_voxels"],
        "do_oversampling": int(bool(g["do_oversampling"])),
        "flat_mode": "per-position grid, (yd,zd)-matched and asserted",
        "flat_donor_xs": diag["flat_donor"],
        "flat_grid_planes": diag["grid_planes"],
        "flat_drift_rescale": cfg["flats"]["drift_rescale"],
        "flat_drift_ref": cfg["flats"]["drift_ref"],
        "flat_openbeam_by_xs": diag.get("openbeam_by_xs"),
        "geom_from_poslog": g["geom_from_poslog"],
        "source_range_mm": grid["source_range_px"] * px * 1e-3,
        "det_range_mm": grid["det_range_px"] * px * 1e-3,
        "sod_mm": grid["sod"] * px * 1e-3 / 1.0,
        "sdd_mm": grid["sdd"] * px * 1e-3 / 1.0,
        "std_thr": cfg["flats"]["std_thr"],
        "dead_pixel_frac": diag["dead_frac"],
        "flat_median_counts": diag["flat_median"],
        "clip_stats_pct_ge1": clip_stats,
        "package_version": __version__,
        "git_commit": git_commit(),
        "recipe": cfg,
        "history": result.get("history"),
    }
    return md


def next_free_stem(out_dir, name, date=None):
    """<name>_<YYYY-MM-DD>, then _1, _2, ... so nothing is ever overwritten (cell 87)."""
    date = date or datetime.today().strftime("%Y-%m-%d")
    stem = f"{name}_{date}"
    counter = 1
    while os.path.exists(os.path.join(out_dir, stem + ".pt")):
        stem = f"{name}_{date}_{counter}"
        counter += 1
    return stem


def save_outputs(x, metadata, out_dir, name, save_npy=False, date=None):
    """Write <stem>.pt ({"tensor", "metadata"}), <stem>.meta.json and optionally <stem>.npy."""
    import torch

    os.makedirs(out_dir, exist_ok=True)
    stem = next_free_stem(out_dir, name, date)
    pt = os.path.join(out_dir, stem + ".pt")
    torch.save({"tensor": x.detach().cpu() if hasattr(x, "detach") else x, "metadata": metadata}, pt)
    with open(os.path.join(out_dir, stem + ".meta.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(metadata), f, indent=1)
    if save_npy:
        np.save(os.path.join(out_dir, stem + ".npy"), x.detach().cpu().numpy())
    print(f"Tensor saved as {pt}")
    return pt
