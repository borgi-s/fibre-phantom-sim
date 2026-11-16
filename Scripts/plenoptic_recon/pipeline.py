"""End-to-end driver: load, flat-field, build geometry, solve, save."""
from __future__ import annotations

import os

from . import advacam_io, geometry
from .outputs import build_metadata, save_outputs
from .preprocess import preprocess


def load_data(cfg):
    d, f = cfg["data"], cfg["flats"]
    img_dir = advacam_io.find_img_dir(d["root"], d["dataset"], d["pattern"], d.get("img_dir_override"))
    log_dir = advacam_io.find_log_dir(img_dir)
    print(f"IMG_DIR = {img_dir}\nLOG_DIR = {log_dir}\n")
    data = advacam_io.load_plenoptic_with_flats(
        img_dir, log_dir, d["pattern"], std_thr=f["std_thr"], dead_lo=f["dead_lo"], dead_hi=f["dead_hi"],
        dead_max_frac=f["dead_max_frac"], flat_donor=f["donor"], drift_rescale=f["drift_rescale"],
        drift_ref=f["drift_ref"], frame_shape=tuple(cfg["geometry"]["det_shape"]))
    return data, img_dir


def resolve_geometry(cfg, data):
    """Grid arrays for the recipe, using the poslog travel when geom_from_poslog is true."""
    g = cfg["geometry"]
    xs0 = data.unique_xs[0]
    sr_meas, dr_meas = geometry.travel_from_poslog(data.diag, xs0)
    print(f"recipe           source_range {g['source_range_mm']:.2f} mm   det_range {g['det_range_mm']:.2f} mm")
    if g["geom_from_poslog"]:
        grid = geometry.grid_from_cfg(cfg, travel_mm=(sr_meas, dr_meas))
        print("USING poslog-measured travel (geom_from_poslog = true)")
    else:
        grid = geometry.grid_from_cfg(cfg)
        print("USING recipe travel (geom_from_poslog = false)")
    if abs(g["det_range_mm"] - dr_meas) / dr_meas > 0.01:
        print(f"  NOTE: recipe and measured det_range differ by "
              f"{100 * (g['det_range_mm'] - dr_meas) / dr_meas:+.1f}% ({g['det_range_mm'] - dr_meas:+.2f} mm).")
    return grid


def run(cfg, out_dir=None, name=None, device="cuda"):
    """Run the recipe. Returns the path of the saved .pt."""
    planes = list(cfg["planes"])
    g, s = cfg["geometry"], cfg["solver"]
    data, img_dir = load_data(cfg)
    n_planes = len(data.unique_xs)
    if max(planes) >= n_planes:
        raise ValueError(f"planes {planes} but the dataset has {n_planes} xs planes {data.unique_xs}")
    n_proj = next(iter(data.scans_by_xs.values())).shape[2]

    grid = resolve_geometry(cfg, data)
    geometry.check_ray_count(grid, n_proj, g["grid_n"])
    geometry.check_grid_order(data.diag, grid, data.unique_xs[0])

    sel = [data.unique_xs[i] for i in planes]
    processed, clip_stats = preprocess({k: data.scans_by_xs[k] for k in sel},
                                       {k: data.flats_by_xs[k] for k in sel}, data.dead, cor=g["cor"])
    projections = [processed.get(xs) for xs in data.unique_xs]

    A_ops, A_ops_OS, grid = geometry.build_operators(cfg, n_planes, grid=grid, planes=planes)

    if s["kind"] == "adam_paper":
        from .solvers.adam_paper import run_adam_paper

        result = run_adam_paper(A_ops, A_ops_OS, projections, planes, s, g["vol_shape"],
                                do_oversampling=g["do_oversampling"], device=device)
    elif s["kind"] == "cg":
        from .solvers.cg import run_cg

        result = run_cg(A_ops, projections, planes, s, g["vol_shape"], device=device)
    else:
        raise ValueError(f"unknown solver.kind {s['kind']!r}")

    md = build_metadata(cfg, data, grid, planes, clip_stats, result, img_dir)
    out_dir = out_dir or cfg["output"]["dir"]
    return save_outputs(result["x"], md, out_dir, name or cfg["name"], save_npy=cfg["output"]["save_npy"])


def info(cfg):
    """Print the resolved recipe and the geometry; touches neither GPU nor data."""
    import json

    from .geometry import grid_from_cfg

    cfg_print = {k: v for k, v in cfg.items() if not k.startswith("_")}
    print(json.dumps(cfg_print, indent=1, default=str))
    grid = grid_from_cfg(cfg)
    g = cfg["geometry"]
    px = grid["recon_pixel_size"]
    print("\nGeometry (recipe travel)")
    print(f"  recon pixel size     {px} um, grid {g['grid_n']} x {g['grid_n']} = {grid['det_vu'].shape[-1]} rays")
    print(f"  source range         {grid['source_range_mm']} mm = {grid['source_range_px']:.1f} voxels")
    print(f"  det range            {grid['det_range_mm']} mm = {grid['det_range_px']:.1f} voxels "
          f"({grid['det_range_px'] / grid['source_range_px']:.3f}x source range)")
    print(f"  SOD / SDD            {g['sod_mm']} / {g['sdd_mm']} mm = {grid['sod']:.1f} / {grid['sdd']:.1f} voxels")
    print(f"  magnification        {grid['sdd'] / grid['sod']:.4f}")
    print(f"  detector pixel       {grid['pixel']} voxels, volume {tuple(g['vol_shape'])} (nz,ny,nx), "
          f"z offset {g['vol_z_offset_pix']}")
    print(f"  extra z (voxels)     {g['extra_z_distance_voxels']}  planes to run {cfg['planes']}")
    if g["geom_from_poslog"]:
        print("  geom_from_poslog is true: the travel above is replaced by the poslog measurement at run time.")
    print(f"  data root            {cfg['data']['root']} (exists: {os.path.isdir(cfg['data']['root'])})")
