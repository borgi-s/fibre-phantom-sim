import numpy as np
import pytest

pytest.importorskip("cv2")

from plenoptic_recon import advacam_io as io  # noqa: E402
from plenoptic_recon.tests.fakedata import SHAPE, make_fake_dataset  # noqa: E402


def _load(root, **kw):
    return io.load_plenoptic_with_flats(str(root), str(root), "Image_26_*_Event.txt",
                                        frame_shape=SHAPE, **kw)


def test_pairing_donor_sharing_and_dead(tmp_path):
    _, exp = make_fake_dataset(tmp_path)
    d = _load(tmp_path)
    assert d.unique_xs == [130.0, 130.5]
    for xs in d.unique_xs:
        assert d.scans_by_xs[xs].shape == (16, 16, 9)
        assert d.flats_by_xs[xs].shape == (16, 16, 9)
    assert d.diag["flat_donor"] == 130.0
    assert d.diag["grid_planes"] == [130.0]
    # donor plane keeps its own grid unscaled; plane 2 is the donor grid times post/post
    assert d.flats_by_xs[130.5] is not d.flats_by_xs[130.0]
    c = d.diag["centre_by_xs"]
    scale = c[130.5]["post"] / c[130.0]["post"]  # drift_ref 'post' on both planes
    assert scale == pytest.approx(exp["drift_scale"], rel=1e-3)
    np.testing.assert_allclose(d.flats_by_xs[130.5], d.flats_by_xs[130.0] * scale, rtol=1e-6)
    # the centre pre/post flats were stripped: flats are ~12000 grid frames, not 12100 / 12700
    assert abs(float(d.flats_by_xs[130.0].mean()) - 12000.0) < 50.0
    # dead pixel found (after the rot90 of the loader) and inpainted in the grid flats
    raw = np.zeros(SHAPE, np.uint8)
    raw[exp["dead_raw"]] = 1
    expected_dead = np.rot90(raw, 1, axes=(0, 1))
    np.testing.assert_array_equal(d.dead, expected_dead)
    r, c = np.argwhere(expected_dead)[0]
    assert d.flats_by_xs[130.0][r, c].min() > 11000.0
    assert d.diag["dead_frac"] == pytest.approx(1 / 256)


def test_shuffled_flat_grid_raises(tmp_path):
    make_fake_dataset(tmp_path, shuffle_flats=True)
    with pytest.raises(ValueError, match="mismatch"):
        _load(tmp_path)


def test_bad_flat_count_raises(tmp_path):
    root, _ = make_fake_dataset(tmp_path)
    import glob
    import os

    files = sorted(glob.glob(os.path.join(str(root), "*_Event.txt")))
    # remove one grid flat of plane 1 (with its poslog): 10 flats for 9 projections
    victim = files[1 + 9 + 2]
    os.remove(victim)
    os.remove(victim[:-len("_Event.txt")] + ".poslog")
    with pytest.raises(ValueError, match="flats"):
        _load(tmp_path)


def test_find_img_dir(tmp_path):
    sub = tmp_path / "ds" / "ds"
    sub.mkdir(parents=True)
    (sub / "Image_26_000000_Event.txt").write_text("1")
    assert io.find_img_dir(str(tmp_path), "ds", "Image_26_*_Event.txt") == str(sub)
    assert io.find_img_dir(str(tmp_path), "ds", "x", override="/abs") == "/abs"
    with pytest.raises(FileNotFoundError):
        io.find_img_dir(str(tmp_path), "ds", "nomatch_*")


def test_read_frame_wrong_size(tmp_path):
    p = tmp_path / "f.txt"
    p.write_text("1 2 3")
    with pytest.raises(ValueError):
        io.read_frame(str(p), (2, 2))


def test_inpaint_fills_masked_pixel():
    img = np.full((16, 16), 100.0, np.float32)
    img[5, 5] = 0.0
    mask = np.zeros((16, 16), np.uint8)
    mask[5, 5] = 1
    out = io.inpaint_image(img, mask)
    assert abs(out[5, 5] - 100.0) < 1.0
