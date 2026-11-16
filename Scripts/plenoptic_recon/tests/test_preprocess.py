import numpy as np
import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

from plenoptic_recon.preprocess import preprocess  # noqa: E402


def test_known_ratio_layout_and_clip():
    H, W, n = 5, 7, 3
    flats = np.full((H, W, n), 1000.0, np.float32)
    scans = np.full((H, W, n), 500.0, np.float32)  # ratio 0.5
    scans[:, :, 1] = 2000.0  # ratio 2 -> negative -log, not clamped from above
    scans[0, 0, 2] = 0.1  # ratio 1e-4 -> clipped to 1e-3
    dead = np.zeros((H, W), np.uint8)
    out, clip = preprocess({130.0: scans}, {130.0: flats}, dead)
    t = out[130.0]
    assert t.dtype == torch.float32 and tuple(t.shape) == (H, n, W)
    np.testing.assert_allclose(t[:, 0, :].numpy(), -np.log(0.5), rtol=1e-6)
    np.testing.assert_allclose(t[:, 1, :].numpy(), -np.log(2.0), rtol=1e-6)
    assert t[0, 2, 0].item() == pytest.approx(-np.log(1e-3), rel=1e-6)
    assert t[1, 2, 1].item() == pytest.approx(-np.log(0.5), rel=1e-6)
    # only the ratio=2 frame is >= 1: 1 of 3 frames
    assert clip[130.0] == pytest.approx(100.0 / 3)


def test_layout_not_symmetric():
    """out[r, k, c] == -log(scan[r, c, k] / flat[r, c, k])."""
    rng = np.random.default_rng(0)
    H, W, n = 4, 6, 5
    scans = rng.uniform(100, 900, (H, W, n)).astype(np.float32)
    flats = rng.uniform(900, 1100, (H, W, n)).astype(np.float32)
    out, _ = preprocess({1.0: scans}, {1.0: flats}, np.zeros((H, W), np.uint8))
    ref = -np.log(np.clip(scans / flats, 1e-3, None)).transpose(0, 2, 1)
    np.testing.assert_allclose(out[1.0].numpy(), ref, rtol=1e-5)


def test_count_mismatch_raises():
    s = np.ones((4, 4, 3), np.float32)
    f = np.ones((4, 4, 2), np.float32)
    with pytest.raises(ValueError):
        preprocess({1.0: s}, {1.0: f}, np.zeros((4, 4), np.uint8))
