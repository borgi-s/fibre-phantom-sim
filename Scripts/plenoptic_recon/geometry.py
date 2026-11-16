"""Plenoptic scan geometry from a recipe (port of notebook cells 35, 36, 44, 45, 50).

The ASTRA vector geometry, projector creation and torch operator are reused from
phantom_sim.geometry. Everything here that does not touch ASTRA runs on a CPU-only box.
"""
from __future__ import annotations

import numpy as np

from phantom_sim.geometry import build_plenoptic_geometry, plenoptic_grid


def _ref_mask(diag, xs_ref):
    if xs_ref is None:
        xs_ref = float(np.min(diag["xs_per"]))
    return (~diag["is_flat"]) & (diag["pos"]["xs"] == xs_ref)


def travel_from_poslog(diag, xs_ref=None, verbose=True):
    """Scan travel MEASURED from the poslogs of the reference plane (notebook cell 35).

    Returns (source_range_mm, det_range_mm): source_range is the half-travel of the sample,
    det_range the half-travel of the detector RELATIVE to the sample. Warns when the y and
    z travels differ by more than 1% (the square-grid model cannot represent that).
    """
    ref = _ref_mask(diag, xs_ref)
    ys, zs = diag["pos"]["ys"][ref], diag["pos"]["zs"][ref]
    yd, zd = diag["pos"]["yd"][ref], diag["pos"]["zd"][ref]
    sr_y = 0.5 * (ys.max() - ys.min())
    sr_z = 0.5 * (zs.max() - zs.min())
    dr_y = 0.5 * ((yd - ys).max() - (yd - ys).min())
    dr_z = 0.5 * ((zd - zs).max() - (zd - zs).min())
    sr = 0.5 * (sr_y + sr_z)
    dr = 0.5 * (dr_y + dr_z)
    if verbose:
        print(f"poslog-measured  source_range: y {sr_y:.2f}  z {sr_z:.2f}  -> {sr:.2f} mm")
        print(f"poslog-measured  det_range   : y {dr_y:.2f}  z {dr_z:.2f}  -> {dr:.2f} mm")
    if max(abs(sr_y - sr_z) / sr, abs(dr_y - dr_z) / dr) > 0.01:
        print("  WARNING: the y and z travels differ by more than 1%. The square-grid model "
              "cannot represent that; check the poslogs before trusting this recon.")
    return float(sr), float(dr)


def grid_from_cfg(cfg, travel_mm=None):
    """Build the source/detector grid and distances in recon voxels (no ASTRA needed).

    travel_mm: optional (source_range_mm, det_range_mm) overriding the recipe values; the
    pipeline passes the poslog-measured pair when geometry.geom_from_poslog is true.
    """
    g = cfg["geometry"]
    px = float(g["recon_pixel_size_um"])
    sr_mm, dr_mm = travel_mm if travel_mm is not None else (g["source_range_mm"], g["det_range_mm"])
    source_range = sr_mm * 1e3 / px
    det_range = dr_mm * 1e3 / px
    src_vu, det_vu = plenoptic_grid(source_range, det_range, n=int(g["grid_n"]))
    n = int(g["grid_n"])
    return dict(
        recon_pixel_size=px,
        source_range_mm=float(sr_mm), det_range_mm=float(dr_mm),
        source_range_px=source_range, det_range_px=det_range,
        sources_v=np.linspace(-source_range, source_range, n),
        sources_u=np.linspace(source_range, -source_range, n),
        det_v=np.linspace(det_range, -det_range, n),
        det_u=np.linspace(-det_range, det_range, n),
        src_vu=src_vu, det_vu=det_vu,
        sod=g["sod_mm"] * 1e3 / px,
        sdd=g["sdd_mm"] * 1e3 / px,  # total source-detector distance, passed as detector_z
        pixel=g["det_pixel_um"] / px,
    )


def check_ray_count(grid, n_proj, grid_n=None):
    """Guard (cell 35): the geometry must build exactly as many rays as there are projections."""
    n_rays = grid["det_vu"].shape[-1]
    assert n_rays == n_proj, (
        f"geometry builds {n_rays} projections but the data has {n_proj} per position. "
        f"Check geometry.grid_n ({grid_n}).")
    print(f"geometry OK: {n_rays} modelled rays == {n_proj} measured projections")


def first_change(a):
    return int(np.argmax(a != a[0])) if (a != a[0]).any() else -1


def check_grid_order(diag, grid, xs_ref=None, verbose=True):
    """Fast/slow axis order of the model against the poslog acquisition order (cell 36).

    Raises AssertionError if inverted. Also returns the worst sign-corrected position
    residual in mm (measures only; an amplitude mismatch is reported, not raised).
    """
    m = diag["pos"]
    sel = _ref_mask(diag, xs_ref)
    ys, zs = m["ys"][sel], m["zs"][sel]
    yd, zd = m["yd"][sel], m["zd"][sel]
    to_mm = grid["recon_pixel_size"] * 1e-3
    src_vu, det_vu = grid["src_vu"], grid["det_vu"]

    assert first_change(yd) == first_change(src_vu[0]) and first_change(zd) == first_change(src_vu[1]), \
        "meshgrid fast/slow axis does not match the acquisition order"

    rep_src_fast = -(ys - ys.mean())
    rep_src_slow = -(zs - zs.mean())
    rep_det_fast = (yd - ys) - (yd - ys).mean()
    rep_det_slow = (zd - zs) - (zd - zs).mean()
    worst = 0.0
    for lbl, mod, rep in (("src fast (x)", src_vu[0] * to_mm, rep_src_fast),
                          ("src slow (y)", src_vu[1] * to_mm, rep_src_slow),
                          ("det fast (x)", det_vu[0] * to_mm, rep_det_fast),
                          ("det slow (y)", det_vu[1] * to_mm, rep_det_slow)):
        c = float(np.corrcoef(mod, rep)[0, 1])
        resid = float(np.abs(mod - np.sign(c) * rep).max())  # sign-corrected
        worst = max(worst, resid)
        if verbose:
            print(f"  {lbl:14s} corr {c:+7.3f}  residual max {resid:8.3f} mm")
    if verbose:
        print(f"worst sign-corrected residual: {worst:.3f} mm = {worst / 55e-3:.0f} detector pixels")
        if worst > 1.0:
            print(f"  WARNING: {worst:.2f} mm of position error is being modelled. The position "
                  "refinement will spend its budget absorbing a systematic geometry error.")
    return worst


def build_operators(cfg, n_planes, grid=None, planes=None):
    """Build the ASTRA cuda3d operators. Requires astra + CUDA.

    Returns (A_ops, A_ops_OS, grid). A_ops[i] / A_ops_OS[i] are the plane-i operators at
    detector (256,256) / oversampled (356,356). Plane i >= 1 sits extra_z[i-1] voxels
    further from the source and closer to the detector, exactly as in the notebook.
    planes: optional iterable of plane indices to build; the rest are left as None (saves
    GPU memory when only a subset is reconstructed).
    """
    from phantom_sim.geometry import XrayOperator, make_plenoptic_projector

    g = cfg["geometry"]
    if grid is None:
        grid = grid_from_cfg(cfg)
    extra_z = list(g["extra_z_distance_voxels"])
    if n_planes > len(extra_z) + 1:
        raise ValueError(f"{n_planes} planes requested but only {len(extra_z)} extra_z offsets")
    todo = set(range(n_planes)) if planes is None else set(planes)
    n_rays = grid["det_vu"].shape[-1]
    vol_shape = tuple(g["vol_shape"])
    A_ops, A_ops_OS = [], []
    for i in range(n_planes):
        if i not in todo:
            A_ops.append(None)
            A_ops_OS.append(None)
            continue
        e = 0.0 if i == 0 else extra_z[i - 1]
        geom = build_plenoptic_geometry(grid["src_vu"], grid["det_vu"],
                                        vol_z0_pix=grid["sod"] + e, detector_z=grid["sdd"] - e,
                                        pixel_size_x=grid["pixel"], pixel_size_y=grid["pixel"])
        for shape, store in ((g["det_shape"], A_ops), (g["det_shape_oversampled"], A_ops_OS)):
            pid, _ = make_plenoptic_projector(vol_shape, geom, [shape[0], shape[1], n_rays],
                                              super_sampling=g["super_sampling"],
                                              vol_z_offset_pix=g["vol_z_offset_pix"])
            store.append(XrayOperator(pid))
    return A_ops, A_ops_OS, grid
