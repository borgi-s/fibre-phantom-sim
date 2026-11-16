"""The published solver loop on CPU with a small dense linear operator in place of ASTRA."""
import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")

from phantom_sim.geometry import make_projection_fn  # noqa: E402
from plenoptic_recon.recipe import DEFAULTS  # noqa: E402
from plenoptic_recon.solvers.adam_paper import make_cube_mask, multibang_penalty, run_adam_paper  # noqa: E402

VOL = (4, 6, 6)
NPROJ = 2


class DenseOp:
    def __init__(self, out_shape, seed):
        g = torch.Generator().manual_seed(seed)
        n_out = out_shape[0] * out_shape[1] * out_shape[2]
        self.W = torch.randn(n_out, VOL[0] * VOL[1] * VOL[2], generator=g) * 0.01
        self.out_shape = out_shape

    def __call__(self, x):
        return (self.W @ x.detach().reshape(-1)).reshape(self.out_shape)

    def T(self, y):
        return (self.W.T @ y.detach().reshape(-1)).reshape(VOL)


def _setup(n_planes=2):
    A = [DenseOp((8, NPROJ, 8), i) for i in range(n_planes)]
    A_os = [DenseOp((108, NPROJ, 108), 10 + i) for i in range(n_planes)]
    g = torch.Generator().manual_seed(5)
    proj = [torch.rand(8, NPROJ, 8, generator=g) for _ in range(n_planes)]
    return A, A_os, proj


def _cfg(**kw):
    s = copy.deepcopy(DEFAULTS["solver"])
    s.update(kw)
    return s


def test_runs_and_respects_shapes_clamp_and_gate():
    A, A_os, proj = _setup()
    res = run_adam_paper(A, A_os, proj, [0, 1], _cfg(n_iter=3), VOL, projection_fn=make_projection_fn(),
                         log=lambda *_: None)
    assert tuple(res["x"].shape) == VOL
    assert tuple(res["shifts_vert"].shape) == (NPROJ, 2) and tuple(res["shifts_hor"].shape) == (NPROJ, 2)
    assert len(res["history"]["loss"]) == 3
    assert all(v == 0.0 for v in res["history"]["mbp"])  # multibang gated off (mbp_start 500)
    assert float(res["x"].min()) >= -1e-5 and float(res["x"].max()) <= 100.0
    assert torch.isfinite(res["x"]).all() and all(torch.isfinite(torch.tensor(res["history"]["loss"])))
    assert res["history"]["tvy"] == [0.0] * 3  # zero weight is skipped
    assert res["history"]["tvz"][0] >= 0.0


def test_multibang_gate_opens_at_mbp_start(monkeypatch):
    import plenoptic_recon.solvers.adam_paper as ap

    # the real cube mask is empty for a 4x6x6 volume, so use an all-ones mask here
    monkeypatch.setattr(ap, "make_cube_mask", lambda shape, device=None: torch.ones(tuple(shape), device=device))
    A, A_os, proj = _setup(1)
    res = run_adam_paper(A, A_os, proj, [0], _cfg(n_iter=2, mbp_start=1), VOL,
                         projection_fn=make_projection_fn(), log=lambda *_: None)
    assert res["history"]["mbp"][0] == 0.0
    assert res["history"]["mbp"][1] > 0.0


def test_non_oversampled_path_and_unused_plane_none():
    A, _, proj = _setup(2)
    proj[1] = None
    res = run_adam_paper(A, [None, None], proj, [0], _cfg(n_iter=2), VOL, do_oversampling=False,
                         projection_fn=make_projection_fn(), log=lambda *_: None)
    assert tuple(res["shifts_vert"].shape) == (NPROJ, 2)
    assert float(res["shifts_vert"][:, 1].abs().max()) == 0.0  # unused plane never moves


def test_loss_decreases_with_big_lr():
    A, A_os, proj = _setup(1)
    res = run_adam_paper(A, A_os, proj, [0], _cfg(n_iter=15, lr=5e-2, tvz=0.0), VOL, do_oversampling=False,
                         projection_fn=make_projection_fn(), log=lambda *_: None)
    h = res["history"]["loss"]
    assert h[-1] < h[0]


def test_multibang_penalty_and_cube_mask():
    c = torch.tensor([3.5e-4, 4.78e-4, 6.2e-4])
    p = multibang_penalty(torch.tensor([0.0, 4.78e-4]), 2.5e-5, c)
    assert float(p[0]) == pytest.approx(1.0) and float(p[1]) == pytest.approx(0.0, abs=1e-6)
    m = make_cube_mask((120, 120, 120))
    assert m.sum() == 20 ** 3 and m[0].sum() == 0
