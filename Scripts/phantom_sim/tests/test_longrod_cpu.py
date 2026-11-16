"""CPU tests of the long-rod driver (no GPU, no ASTRA): fibre z-interpolation, rasteriser vs the existing
voxeliser, geometry vectors, weight conversion, metrics, noise, and the block CG on a toy dense operator."""

import numpy as np
import pytest

from phantom_sim import run_plenoptic_longrod as lr
from phantom_sim.phantom import voxelize_config
from phantom_sim.run_plenoptic_waypoint import _catmull_rom


@pytest.fixture(scope="module")
def smoke_cfg():
    return lr.Cfg.smoke()


@pytest.fixture(scope="module")
def smoke_fibres(smoke_cfg):
    return lr.build_fibres(5.0, 0, smoke_cfg)


def test_catmull_rom_at_matches_grid_helper():
    rng = np.random.default_rng(0)
    K, N = 5, 7
    Y = rng.normal(size=(K, 2, N))
    depth = 4 * (K - 1) + 1
    ref = _catmull_rom(Y, depth)
    u = np.arange(depth) * (K - 1) / (depth - 1)
    assert np.allclose(lr.catmull_rom_at(Y, u), ref, atol=1e-12)


def test_fibre_centres_are_a_function_of_z_not_of_the_grid(smoke_fibres):
    z_a = lr.slab_z_um(lr.Cfg()) + 0.0  # 2 um slab grid
    z_b = np.arange(-500.0, 501.0, 10.0)  # 10 um grid
    c_a = smoke_fibres.centres_um(z_a)
    c_b = smoke_fibres.centres_um(z_b)
    # z = -499 .. is not on the 10 um grid; use common points explicitly
    common = np.array([-500.0, -250.0, 0.0, 250.0, 500.0])
    assert np.allclose(smoke_fibres.centres_um(common), smoke_fibres.centres_um(common[::-1])[::-1])
    i_b = np.searchsorted(z_b, common)
    assert np.allclose(c_b[i_b], smoke_fibres.centres_um(common))
    assert c_a.shape == (500, 2, smoke_fibres.radii.size)
    # pack at z = 0 is the packed cross-section
    assert np.allclose(smoke_fibres.centres_um(np.array([0.0]))[0], smoke_fibres.base)


def test_slab_fibres_identical_for_every_rod_length(smoke_cfg):
    f1 = lr.build_fibres(1.0, 3, smoke_cfg)
    f5 = lr.build_fibres(5.0, 3, smoke_cfg)
    z = np.linspace(-500.0, 500.0, 41)
    assert np.allclose(f1.centres_um(z), f5.centres_um(z))
    assert np.allclose(f1.radii, f5.radii)


def test_waypoint_step_statistics(smoke_fibres):
    steps = np.diff(smoke_fibres.ctrl[smoke_fibres.kmax:], axis=0)  # + side
    assert abs(float(steps.std()) - lr.WANDER_UM) < 0.25 * lr.WANDER_UM
    r = smoke_fibres.radii
    assert r.min() >= 5.5 - 1e-9 and r.max() <= 9.5 + 1e-9


def test_rasterizer_equals_existing_voxeliser():
    n, vox = 41, 2.0
    # well separated fibres at generic positions (no union / max ambiguity, no exact ties)
    cent = np.array([[-20.31, -3.77, 14.52, 30.13], [-9.43, 21.07, -25.61, 3.29]])
    radii = np.array([6.3, 5.7, 7.1, 6.0])
    cfg = np.repeat(cent[None], 3, axis=0)
    ref = voxelize_config(cfg, radii, (n, n), vox, axis=0, mu_fibre=1.0, mu_matrix=0.0, supersample=4)
    rod_sub = lr.rod_subsample_mask(n, vox, 4, 1e9)
    for z in range(3):
        cov = lr.rasterize_slice(cent, radii, vox, n, 4, rod_sub)
        assert np.allclose(cov, ref[z], atol=1e-6)


def test_rasterized_volume_air_outside_rod_and_resin_inside(smoke_cfg, smoke_fibres):
    n = smoke_cfg.gt_n_lat
    vol = lr.rasterize_volume(smoke_fibres, np.array([-300.0, 0.0, 400.0]), smoke_cfg.vox_um, n, smoke_cfg.ss)
    assert vol.shape == (3, n, n) and vol.dtype == np.float32
    inner = lr.disc_mask(n, smoke_cfg.vox_um, smoke_cfg.rod_r_um - 2 * smoke_cfg.vox_um)
    outer = ~lr.disc_mask(n, smoke_cfg.vox_um, smoke_cfg.rod_r_um + 2 * smoke_cfg.vox_um)
    assert np.all(vol[:, outer] == 0.0)
    assert vol[:, inner].min() >= lr.MU_RESIN - 1e-6 and vol.max() <= lr.MU_GLASS + 1e-6
    frac = (vol[1][inner] - lr.MU_RESIN).mean() / (lr.MU_GLASS - lr.MU_RESIN)
    assert 0.2 < frac < 0.7  # fibre fraction near 0.5 (walks are not re-packed, edge fibres clipped)


def test_full_size_config_numbers():
    c = lr.Cfg()
    assert (c.gt_n_lat, c.gt_nz_slab, c.rec_outer_n_lat) == (502, 500, 130)
    assert c.rec_slab_shape == (650, 560, 560)
    assert (c.rec_slab_shape[1] - c.gt_n_lat) % 2 == 0 and (c.rec_slab_shape[0] - c.gt_nz_slab) % 2 == 0
    s = lr.Cfg.smoke()
    assert (s.rec_slab_shape[1] - s.gt_n_lat) % 2 == 0 and (s.rec_slab_shape[0] - s.gt_nz_slab) % 2 == 0


def test_synth_motors_run2_layout():
    geo = lr.synth_motors(21, 19.0, 22.8, 2, 0.225)
    assert geo.shape == (1764, 4)
    # detector grid centred on 0, pitch 19 mm; sample follows it divided by M, tiles add +-0.225
    assert set(np.round(np.unique(geo[:, 2]), 6)) == set(np.round(np.arange(-10, 11) * 19.0, 6))
    d = geo[:, 0] - geo[:, 2] / 22.8
    assert set(np.round(np.unique(d), 6)) == {-0.225, 0.225}
    d = geo[:, 1] - geo[:, 3] / 22.8
    assert set(np.round(np.unique(d), 6)) == {-0.225, 0.225}
    assert lr.synth_motors(3, 19.0, 22.8, 2, 0.225).shape == (36, 4)


def test_cone_vectors_mm_central_view_not_divided_by_voxel():
    geo = np.array([[0.0, 0.0, 0.0, 0.0]])
    v = lr.cone_vectors_mm(geo, 1124.46, 22.8)
    sod = 1124.46 / 22.8
    assert np.allclose(v[0, :3], [0.0, 0.0, -sod])
    assert np.allclose(v[0, 3:6], [0.0, 0.0, 1124.46 - sod])
    assert v[0, 6] == 0.055 and v[0, 10] == 0.055 and v[0, 7] == 0 and v[0, 9] == 0
    # a grid view: ray through the volume centre goes to the detector point (zd, yd) - the sample offset
    g = np.array([[19.0 / 22.8, -38.0 / 22.8, 19.0, -38.0]])
    v = lr.cone_vectors_mm(g, 1124.46, 22.8)
    t = sod / 1124.46  # fraction of the ray at beam depth 0
    x_at_0 = v[0, 0] + t * (v[0, 3] - v[0, 0])
    y_at_0 = v[0, 1] + t * (v[0, 4] - v[0, 1])
    assert abs(x_at_0) < 1e-9 and abs(y_at_0) < 1e-9


def test_block_extents_z_offset_and_anisotropy():
    ex = lr.block_extents((10, 20, 30), (0.1, 0.01, 0.02), 0.65)
    assert ex == (-0.3, 0.3, -0.1, 0.1, 0.65, 1.65)


def test_wz_conversion():
    assert lr.wz_mm(2e7, 0.002) == pytest.approx(2e7 * 0.002**2)
    # same physical z-gradient weight at 10 um axial voxels: (dz_s / dz_o)^2 smaller
    assert lr.wz_mm(2e7, 0.010) == pytest.approx(2e7 * 0.002**2 * (0.002 / 0.010) ** 2)


def test_core_stats_and_crop_and_perfect_recon_metrics(smoke_cfg, smoke_fibres):
    gt = lr.rasterize_volume(smoke_fibres, lr.slab_z_um(smoke_cfg), smoke_cfg.vox_um, smoke_cfg.gt_n_lat,
                             smoke_cfg.ss)
    rec = np.zeros(smoke_cfg.rec_slab_shape, np.float32)
    nz, ny, nx = gt.shape
    dz, dy = (rec.shape[0] - nz) // 2, (rec.shape[1] - ny) // 2
    rec[dz:dz + nz, dy:dy + ny, dy:dy + nx] = gt
    st, gst, rc = lr.slab_metrics(rec, gt, smoke_cfg)
    assert np.array_equal(rc, gt)
    assert st["corr"] == pytest.approx(1.0)
    assert 0.0 < st["fibre_fraction"] < 1.0 and st["cnr"] > 2.0
    assert st["fibre_fraction"] == pytest.approx(gst["fibre_fraction"])


def test_apply_noise_poisson_log_domain():
    torch = pytest.importorskip("torch")
    p = torch.full((200, 200), 0.62)
    gen = torch.Generator().manual_seed(0)
    b = lr.apply_noise(p, p, lr.COUNTS0, gen)
    lam = lr.COUNTS0 * float(np.exp(-0.62))
    assert abs(float(b.mean()) - 0.62) < 0.01
    assert float(b.var()) == pytest.approx(1.0 / lam, rel=0.1)
    # full projection larger than the 1 mm one: same noise, shifted mean
    gen = torch.Generator().manual_seed(0)
    b2 = lr.apply_noise(p + 1.5, p, lr.COUNTS0, gen)
    assert torch.allclose(b2 - 1.5, b, atol=1e-5)


def test_cli_validation():
    with pytest.raises(SystemExit):
        lr.main(["--out", "x", "--length-mm", "5", "--variant", "control"])
    with pytest.raises(SystemExit):
        lr.main(["--out", "x", "--length-mm", "1", "--variant", "a"])


# ---------------------------------------------------------------------------- CG on a toy dense operator
def _toy_block(torch, name, shape, mat, disc, zvalid, w, face_known):
    nvol = int(np.prod(shape))
    Mt = torch.as_tensor(mat, dtype=torch.float32)
    return lr.VolBlock(name, shape, lambda x: Mt @ x.reshape(-1), lambda r: (Mt.T @ r).reshape(shape), disc,
                       zvalid, w, face_known, "cpu"), nvol


def test_block_cg_matches_dense_solution_with_masks_penalty_and_scalar():
    torch = pytest.importorskip("torch")
    from phantom_sim.fastrecon import n_diffs

    rng = np.random.default_rng(2)
    shape = (6, 3, 3)
    m = 90
    mat1 = rng.normal(size=(m, int(np.prod(shape))))
    q = rng.normal(size=m)
    disc = np.ones((3, 3), bool)
    disc[0, 0] = False
    zvalid = np.array([False, True, True, True, True, False])
    w = 0.7
    blk, nvol = _toy_block(torch, "toy", shape, mat1, disc, zvalid, w, True)
    sc = lr.ScalarBlock("s", torch.as_tensor(q, dtype=torch.float32))
    x_true = rng.normal(size=nvol)
    b = (mat1 @ x_true + 0.3 * q + 0.01 * rng.normal(size=m)).astype(np.float32)
    xs, info = lr.solve_cg_blocks([blk, sc], torch.as_tensor(b), n_iter=60, tol=0.0)

    # dense reference: min (1/M)|A x - b|^2 + w/nd * |D x|^2 over the supported unknowns, D = z-diffs in zr
    sup = (disc[None] & zvalid[:, None, None]).ravel()
    cols = np.flatnonzero(sup)
    z0, z1 = blk.zr
    assert (z0, z1) == (1, 5)
    rows = []
    idx = np.arange(nvol).reshape(shape)
    for z in range(z0, z1 - 1):
        for y in range(3):
            for x in range(3):
                r = np.zeros(nvol)
                r[idx[z + 1, y, x]], r[idx[z, y, x]] = 1.0, -1.0
                rows.append(r)
    D = np.array(rows)
    nd = n_diffs(shape)[0]
    Afull = np.hstack([mat1[:, cols], q[:, None]])
    Dfull = np.hstack([D[:, cols], np.zeros((D.shape[0], 1))])
    lhs = np.vstack([Afull / np.sqrt(m), np.sqrt(w / nd) * Dfull])
    rhs = np.concatenate([b / np.sqrt(m), np.zeros(D.shape[0])])
    sol = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    got = np.concatenate([xs[0].numpy().ravel()[cols], xs[1].numpy()])
    assert np.allclose(got, sol, rtol=2e-3, atol=2e-3)
    assert np.all(xs[0].numpy().ravel()[~sup] == 0.0)
    assert info["history"]["obj"][-1] <= info["history"]["obj"][0]


def test_block_cg_objective_plateau_stop():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    shape = (4, 2, 2)
    mat = rng.normal(size=(60, 16))
    blk, _ = _toy_block(torch, "toy", shape, mat, np.ones((2, 2), bool), np.ones(4, bool), 0.1, False)
    b = torch.as_tensor((mat @ rng.normal(size=16)).astype(np.float32))
    _, info = lr.solve_cg_blocks([blk], b, n_iter=300, tol=1e-4)
    assert info["stop_rule"] == "obj_plateau" and info["stop_it"] < 60


def test_coupling_adjoint_and_gradient_match_autograd():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    xs_s = torch.rand((5, 26, 26), generator=gen, dtype=torch.float64)
    xs_o = torch.rand((4, 10, 10), generator=gen, dtype=torch.float64)
    disc = (torch.rand((10, 10), generator=gen) > 0.3).double()
    cp = lr.Coupling(0, 4, 1, 0, 2, (1, 2), disc, 0.7)
    # adjoint of pool + crop: <S x, d> = <x, S^T d>
    d = torch.rand((10, 10), generator=gen, dtype=torch.float64)
    lhs = float((cp._S(xs_s) * d).sum())
    rhs = float((xs_s[4] * cp._ST(d, xs_s.shape)).sum())
    assert lhs == pytest.approx(rhs, rel=1e-12)
    # gradient against autograd
    a = xs_s.clone().requires_grad_(True)
    o = xs_o.clone().requires_grad_(True)
    (i_s, z_s, g_s), (i_o, z_o, g_o), val = cp.grads([a.detach(), o.detach()])
    v = 0.7 * (((torch.nn.functional.avg_pool2d(a[4][None, None], 2)[0, 0][1:-2, 1:-2] - o[0]) * disc) ** 2).sum()
    v.backward()
    assert val == pytest.approx(float(v), rel=1e-12)
    assert torch.allclose(g_s, a.grad[4]) and torch.allclose(g_o, o.grad[0])
    assert float(a.grad[:4].abs().sum()) == 0.0 and float(o.grad[1:].abs().sum()) == 0.0


def test_phys_weight_reduces_to_run2_convention_for_the_slab():
    n = 1000
    assert lr.phys_weight(2e7, n, 0.002**3, 0.002) * n == pytest.approx(lr.wz_mm(2e7, 0.002), rel=1e-12)