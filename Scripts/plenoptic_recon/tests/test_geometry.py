import json
import os

import numpy as np
import pytest

from plenoptic_recon import geometry
from plenoptic_recon.recipe import RECIPES_DIR, load_recipe

pytest.importorskip("yaml")

# Metadata sidecar of the published Zpos1 volume; the test skips when it is not found.
META = os.environ.get(
    "PLENO_REF_META",
    "/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis/handoff_2026-11/reference/"
    "260703_glassfiber_Zpos1_tvz5e3_2026-08-21.meta.json")
PAPER = os.path.join(RECIPES_DIR, "paper_260703.yaml")


def _diag_from_grid(grid, n_xs=1):
    """Poslog-like arrays that agree exactly with the model grid (inverse of cell 36)."""
    to_mm = grid["recon_pixel_size"] * 1e-3
    src, det = grid["src_vu"], grid["det_vu"]
    ys = -src[0] * to_mm
    zs = -src[1] * to_mm
    yd = ys + det[0] * to_mm
    zd = zs + det[1] * to_mm
    n = ys.size
    return dict(is_flat=np.zeros(n, bool), xs_per=np.full(n, 130.0),
                pos=dict(xs=np.full(n, 130.0), ys=ys, zs=zs, yd=yd, zd=zd))


def test_paper_grid_matches_saved_meta():
    if not os.path.isfile(META):
        pytest.skip("reference meta.json not on this machine")
    with open(META, encoding="utf-8") as f:
        md = json.load(f)
    grid = geometry.grid_from_cfg(load_recipe(PAPER))
    for key in ("sources_v", "sources_u", "det_v", "det_u"):
        np.testing.assert_allclose(grid[key], md[key], rtol=1e-12, err_msg=key)
    px = grid["recon_pixel_size"]
    assert px == md["recon_pixel_size"]
    assert grid["source_range_px"] * px == pytest.approx(md["source_range"])
    assert grid["det_range_px"] * px == pytest.approx(md["det_range"])
    assert grid["source_range_px"] * px * 1e-3 == pytest.approx(md["source_range_mm"])
    assert grid["det_range_px"] * px * 1e-3 == pytest.approx(md["det_range_mm"])
    assert grid["sod"] * px * 1e-3 == pytest.approx(md["sod_mm"])
    assert grid["sdd"] * px * 1e-3 == pytest.approx(md["sdd_mm"])
    assert grid["sod"] * px == pytest.approx(md["sample_source_distance"])
    assert grid["sdd"] * px == pytest.approx(md["detector_distance"])
    assert grid["det_vu"].shape[-1] == md["n_proj_per_position"] == 441


def test_paper_values_independent_of_meta():
    grid = geometry.grid_from_cfg(load_recipe(PAPER))
    assert grid["source_range_px"] == pytest.approx(11000.0)
    assert grid["det_range_px"] == pytest.approx(88700.0)
    assert grid["sod"] == pytest.approx(64620.0)
    assert grid["sdd"] == pytest.approx(585785.0)
    assert grid["pixel"] == pytest.approx(27.5)
    assert grid["src_vu"].shape == (2, 441) and grid["det_vu"].shape == (2, 441)


def test_travel_override():
    cfg = load_recipe(PAPER)
    grid = geometry.grid_from_cfg(cfg, travel_mm=(22.2, 167.8))
    assert grid["source_range_px"] == pytest.approx(11100.0)
    assert grid["det_range_px"] == pytest.approx(83900.0)


def test_travel_from_poslog_roundtrip_and_order_check():
    grid = geometry.grid_from_cfg(load_recipe(PAPER))
    diag = _diag_from_grid(grid)
    sr, dr = geometry.travel_from_poslog(diag, 130.0, verbose=False)
    assert sr == pytest.approx(22.0) and dr == pytest.approx(177.4)
    assert geometry.check_grid_order(diag, grid, 130.0, verbose=False) < 1e-6


def test_grid_order_inverted_raises():
    grid = geometry.grid_from_cfg(load_recipe(PAPER))
    diag = _diag_from_grid(grid)
    p = diag["pos"]
    p["yd"], p["zd"] = p["zd"].copy(), p["yd"].copy()  # swap fast/slow axes
    p["ys"], p["zs"] = p["zs"].copy(), p["ys"].copy()
    with pytest.raises(AssertionError, match="acquisition order"):
        geometry.check_grid_order(diag, grid, 130.0, verbose=False)


def test_ray_count_guard():
    grid = geometry.grid_from_cfg(load_recipe(PAPER))
    geometry.check_ray_count(grid, 441)
    with pytest.raises(AssertionError, match="441"):
        geometry.check_ray_count(grid, 420)
