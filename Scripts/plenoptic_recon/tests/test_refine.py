import numpy as np
import pytest

torch = pytest.importorskip("torch")

from plenoptic_recon.refine import position_refinement  # noqa: E402


def _smooth(n_proj=2, size=356, seed=0):
    """Band-limited test sinogram (rows, n_proj, cols), so integer shifts are exact."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    out = np.zeros((size, n_proj, size))
    for k in range(n_proj):
        out[:, k, :] = (np.exp(-((x - 150 - 20 * k) ** 2 + (y - 190) ** 2) / (2 * 25.0 ** 2))
                        + 0.3 * np.sin(2 * np.pi * (3 * x + 2 * y) / size + k))
    return torch.tensor(out, dtype=torch.float32)


def test_zero_shift_is_centre_crop():
    sino = _smooth()
    z = torch.zeros(2)
    out = position_refinement(sino, (256, 2, 256), z, z)
    assert tuple(out.shape) == (256, 2, 256)
    torch.testing.assert_close(out, sino[50:-50, :, 50:-50], atol=1e-5, rtol=0)


@pytest.mark.parametrize("k_v,k_h", [(0, 3), (2, 0), (-4, 5)])
def test_integer_shift_moves_k_pixels(k_v, k_h):
    sino = _smooth()
    sv = torch.full((2,), k_v * 1e-6)
    sh = torch.full((2,), k_h * 1e-6)
    out = position_refinement(sino, (256, 2, 256), sv, sh)
    ref = torch.roll(sino, shifts=(k_v, k_h), dims=(0, 2))[50:-50, :, 50:-50]
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=0)


def test_shifts_are_differentiable():
    sino = _smooth()
    sv = torch.zeros(2, requires_grad=True)
    sh = torch.zeros(2, requires_grad=True)
    out = position_refinement(sino, (256, 2, 256), sv, sh)
    out.sum().backward()
    assert sv.grad is not None and sh.grad is not None
