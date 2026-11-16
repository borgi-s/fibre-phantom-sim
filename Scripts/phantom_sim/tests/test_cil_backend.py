import numpy as np
import pytest

from phantom_sim.cil_backend import cone_vec_to_flex_args
from phantom_sim.geometry import build_plenoptic_geometry, plenoptic_grid


def _geom(n=3):
    src, det = plenoptic_grid(1000.0, 8000.0, n=n)
    return build_plenoptic_geometry(src, det, vol_z0_pix=100.0, detector_z=900.0,
                                    pixel_size_x=27.5, pixel_size_y=27.5)


def test_flex_args_roundtrip_to_cone_vec():
    g = _geom()
    src, det, dx, dy, px, py = cone_vec_to_flex_args(g)
    back = np.hstack([src, det, dx * px, dy * py])
    np.testing.assert_allclose(back, g)
    assert px == pytest.approx(27.5) and py == pytest.approx(27.5)


def test_flex_args_rejects_varying_pixel_size():
    g = _geom()
    g[0, 6] *= 2.0
    with pytest.raises(ValueError):
        cone_vec_to_flex_args(g)


def test_cil_geometry_converts_to_identical_astra_geometry():
    # CPU-only: CIL's own converter must hand ASTRA exactly our cone_vec rows and the
    # same windowed volume (incl. the beam-axis offset) as make_plenoptic_projector.
    pytest.importorskip("cil")
    pytest.importorskip("astra")
    from cil.plugins.astra.utilities import convert_geometry_to_astra_vec_3D
    from phantom_sim.cil_backend import make_cil_geometries
    from phantom_sim.geometry import _vol_geom_args_windowed

    nz, ny, nx = 24, 48, 40
    g = _geom()
    ig, ag = make_cil_geometries((nz, ny, nx), g, [ny, nx, 9], vol_z_offset_pix=5)
    vg, pg = convert_geometry_to_astra_vec_3D(ig, ag)
    assert pg["type"] == "cone_vec"
    assert (pg["DetectorRowCount"], pg["DetectorColCount"]) == (ny, nx)
    np.testing.assert_allclose(pg["Vectors"], g, atol=1e-9)
    Y, X, Z, x0, x1, y0, y1, z0, z1 = _vol_geom_args_windowed((nz, ny, nx), 5)
    assert (vg["GridRowCount"], vg["GridColCount"], vg["GridSliceCount"]) == (Y, X, Z)
    o = vg["option"]
    np.testing.assert_allclose(
        [o["WindowMinX"], o["WindowMaxX"], o["WindowMinY"], o["WindowMaxY"],
         o["WindowMinZ"], o["WindowMaxZ"]], [x0, x1, y0, y1, z0, z1])
