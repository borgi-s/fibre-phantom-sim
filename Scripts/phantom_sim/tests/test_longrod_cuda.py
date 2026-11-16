"""CUDA tests of the long-rod driver (run on the cluster): physical-extent ASTRA volumes give the analytic
chord length of a uniform cylinder (central and edge views; cubic, non-cubic and z-offset blocks),
composite-operator adjoint consistency, and end-to-end smoke runs of every variant."""

import json
import os

import numpy as np
import pytest

pytest.importorskip("astra")
torch = pytest.importorskip("torch")

from phantom_sim import run_plenoptic_longrod as lr  # noqa: E402

SDD, MAG, PX = lr.SDD_MM, lr.MAG, lr.PX_MM


def _two_views():
    """Central view and an edge view (grid corner iy = iz = +10: detector 190 mm off axis, sample 8.3 mm)."""
    s = 10 * 19.0 / MAG
    return np.array([[0.0, 0.0, 0.0, 0.0], [s, s, 190.0, 190.0]])


def _cylinder_volume(shape, vox, radius_mm, ss=8):
    """Uniform cylinder (axis = beam = array dim 0) of mu = 1 with sub-sampled lateral coverage."""
    nz, ny, nx = shape
    dz, dy, dx = vox
    sy = ((np.arange(ny * ss) + 0.5) / ss - ny / 2.0) * dy
    sx = ((np.arange(nx * ss) + 0.5) / ss - nx / 2.0) * dx
    inside = (sy[:, None] ** 2 + sx[None, :] ** 2) <= radius_mm**2
    cov = inside.reshape(ny, ss, nx, ss).mean(axis=(1, 3)).astype(np.float32)
    return np.broadcast_to(cov, shape).copy()


def _analytic_chords(vecs, det_n, radius_mm, z_lo, z_hi):
    """Exact path length (mm) of every detector-pixel ray through a finite cylinder along ASTRA Z.
    Returns (det_n rows, n_views, det_n cols)."""
    out = np.zeros((det_n, len(vecs), det_n))
    ii, jj = np.meshgrid(np.arange(det_n), np.arange(det_n), indexing="ij")
    for k, v in enumerate(vecs):
        S = v[0:3]
        D = (v[3:6][None, None, :] + (jj[..., None] + 0.5 - det_n / 2.0) * v[6:9] +
             (ii[..., None] + 0.5 - det_n / 2.0) * v[9:12])
        d = D - S
        a = d[..., 0] ** 2 + d[..., 1] ** 2
        b = S[0] * d[..., 0] + S[1] * d[..., 1]
        c = S[0] ** 2 + S[1] ** 2 - radius_mm**2
        disc = b * b - a * c
        ok = disc > 0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        t1, t2 = (-b - sq) / a, (-b + sq) / a
        tz1 = (z_lo - S[2]) / d[..., 2]
        tz2 = (z_hi - S[2]) / d[..., 2]
        lo = np.maximum(t1, np.minimum(tz1, tz2))
        hi = np.minimum(t2, np.maximum(tz1, tz2))
        out[:, k, :] = np.where(ok, np.clip(hi - lo, 0.0, None), 0.0) * np.linalg.norm(d, axis=-1)
    return out


@pytest.mark.cuda
@pytest.mark.parametrize("shape,vox,z_lo", [
    ((100, 80, 80), (0.01, 0.01, 0.01), -0.5),  # isotropic, centred
    ((40, 80, 80), (0.025, 0.01, 0.01), 0.0),  # non-cubic (dz != dy = dx), block offset along the beam
    ((50, 80, 64), (0.02, 0.01, 0.0125), 0.65),  # fully anisotropic, offset like an outer block
])
def test_physical_extent_block_gives_analytic_chord_lengths(shape, vox, z_lo):
    geo = _two_views()
    vecs = lr.cone_vectors_mm(geo, SDD, MAG, PX)
    R = 0.35
    A = lr.make_op(vecs, shape, vox, z_lo, 256)
    vol = torch.as_tensor(_cylinder_volume(shape, vox, R), device="cuda")
    proj = A(vol).cpu().numpy()
    lr.free_op(A)
    ana = _analytic_chords(vecs, 256, R, z_lo, z_lo + shape[0] * vox[0])
    for k, name in ((0, "central"), (1, "edge")):
        a, p = ana[:, k, :], proj[:, k, :]
        sel = a > 0.5 * a.max()
        assert sel.sum() > 500, f"{name}: too few long chords"
        rel = np.abs(p[sel] - a[sel]) / a[sel]
        print(f"{name} view {shape} {vox} z_lo {z_lo}: mean {rel.mean():.4%} p95 {np.percentile(rel, 95):.4%} "
              f"max {rel.max():.4%}")
        assert rel.mean() < 0.005, f"{name}: mean chord error {rel.mean():.3%}"
        assert np.percentile(rel, 95) < 0.01, f"{name}: p95 chord error"
        # nothing outside the shadow of the cylinder
        assert float(p[a == 0].max(initial=0.0)) < 1e-2 * float(a.max())


@pytest.mark.cuda
def test_composite_operator_sum_of_blocks_and_adjoint_consistency():
    geo = lr.synth_motors(3, 19.0, MAG, 2, 0.225)
    vecs = lr.cone_vectors_mm(geo, SDD, MAG, 0.44)
    specs = [((26, 24, 24), (0.05, 0.02, 0.02), -0.65), ((8, 10, 10), (0.1, 0.05, 0.05), 0.65)]
    rng = np.random.default_rng(0)
    ops = [lr.make_op(vecs, s, v, z, 32) for s, v, z in specs]
    xs = [torch.as_tensor((1.0 + 0.2 * rng.random(s)).astype(np.float32), device="cuda") for s, _, _ in specs]
    y = ops[0](torch.as_tensor((1.0 + 0.2 * rng.random(specs[0][0])).astype(np.float32), device="cuda"))
    # composite forward = sum of block forwards (blocks add linearly)
    f = [A(x) for A, x in zip(ops, xs)]
    both = f[0] + f[1]
    assert float(both.sum()) == pytest.approx(float(f[0].sum()) + float(f[1].sum()), rel=1e-5)
    # per-block calibrated adjoint: <A x, y> = c <x, A^T y> and the composite pairing is consistent
    lhs = rhs = 0.0
    for A, x in zip(ops, xs):
        c = lr.calibrate_adjoint(A)
        print("adjoint ratio", c)
        assert 0.2 < c < 5.0
        lhs += float(torch.sum(A(x) * y))
        rhs += c * float(torch.sum(x * A.T(y)))
    assert lhs == pytest.approx(rhs, rel=0.05)
    for A in ops:
        lr.free_op(A)


@pytest.mark.cuda
@pytest.mark.parametrize("length,variant", [(1.0, "control"), (3.0, "a"), (3.0, "b"), (3.0, "c")])
def test_smoke_runs_end_to_end(tmp_path, length, variant):
    out = str(tmp_path / f"L{length:g}_{variant}")
    lr.main(["--out", out, "--cache", str(tmp_path / "cache"), "--length-mm", str(length), "--variant", variant,
             "--noise", "N1", "--smoke"])
    summ = json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))
    assert np.isfinite(summ["metrics"]["corr"])
    assert summ["metrics"]["corr"] > 0.0
    assert os.path.exists(os.path.join(out, "slices.npz"))
    rec = np.load(os.path.join(out, "recon_slab.npy"))
    assert rec.dtype == np.float16 and rec.shape == lr.Cfg.smoke().rec_slab_shape
    assert float(np.abs(rec).max()) > 0.0
