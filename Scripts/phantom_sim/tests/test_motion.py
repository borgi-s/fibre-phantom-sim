"""Torch-free tests for the exp14 motion-blur driver's pure helpers. The recon in main() needs CUDA."""

import numpy as np
import pytest

from phantom_sim.run_plenoptic_motion import (
    box_blur_axis0,
    crop_center_axis0,
    exposure_length_um,
    extended_depth,
    build_parser,
    parse_speeds,
    parse_sigmas,
    gauss_blur_yx,
)


def test_constant_volume_stays_constant():
    v = np.full((40, 3, 4), 2.5)
    for L in (3.0, 6.4, 25.0):
        np.testing.assert_allclose(box_blur_axis0(v, L), v, atol=1e-12)


def test_delta_integer_length_is_box():
    v = np.zeros((41, 1, 1))
    v[20] = 1.0
    out = box_blur_axis0(v, 5.0)
    np.testing.assert_allclose(out[18:23, 0, 0], 0.2, atol=1e-12)
    assert out[17, 0, 0] == pytest.approx(0.0, abs=1e-12)
    assert out[23, 0, 0] == pytest.approx(0.0, abs=1e-12)
    assert out.sum() == pytest.approx(1.0)


def test_delta_fractional_length_mass_distribution():
    v = np.zeros((41, 1, 1))
    v[20] = 1.0
    out = box_blur_axis0(v, 4.5)[:, 0, 0]
    # window 4.5 wide: voxels 19..21 see the delta fully; 18 and 22 see 0.75 of it.
    np.testing.assert_allclose(out[19:22], 1.0 / 4.5, atol=1e-12)
    np.testing.assert_allclose(out[[18, 22]], 0.75 / 4.5, atol=1e-12)
    np.testing.assert_allclose(out[[17, 23]], 0.0, atol=1e-12)
    # re-derive: voxel i sees overlap of [i+.5-2.25, i+.5+2.25] with [20,21]
    exp = np.array(
        [
            max(0.0, min(i + 0.5 + 2.25, 21) - max(i + 0.5 - 2.25, 20)) / 4.5
            for i in range(41)
        ]
    )
    np.testing.assert_allclose(out, exp, atol=1e-12)
    assert out.sum() == pytest.approx(1.0)


def test_short_length_is_identity_copy():
    v = np.random.default_rng(0).random((10, 2, 2))
    for L in (0.0, 0.5, 1.0):
        out = box_blur_axis0(v, L)
        np.testing.assert_array_equal(out, v)
        assert out is not v


def test_axis0_invariant_object_unchanged_after_crop():
    nz, L = 16, 9.3
    nz_ext = extended_depth(nz, L)
    ext = np.zeros((nz_ext, 12, 12))
    yy, xx = np.mgrid[:12, :12]
    ext[:, (yy - 6) ** 2 + (xx - 6) ** 2 < 16] = 1.0
    out = crop_center_axis0(box_blur_axis0(ext, L), nz)
    np.testing.assert_allclose(out, crop_center_axis0(ext, nz), atol=1e-12)


def test_crop_center_and_extended_depth():
    assert extended_depth(256, 81.25) % 2 == 0
    assert (extended_depth(256, 81.25) - 256) % 2 == 0
    v = np.arange(10)[:, None]
    np.testing.assert_array_equal(crop_center_axis0(v, 6)[:, 0], np.arange(2, 8))


def test_exposure_length_conversion():
    assert exposure_length_um(0.65, 15.0) == pytest.approx(162.5)
    assert exposure_length_um(0.1, 15.0) == pytest.approx(25.0)
    assert exposure_length_um(1.0, 15.0) == pytest.approx(250.0)
    assert exposure_length_um(0.0, 15.0) == 0.0


def test_parser_speeds():
    a = build_parser().parse_args(["--out", "x"])
    assert parse_speeds(a.speeds_m_per_min) == [0.0, 0.1, 0.4, 0.65, 1.0]
    assert a.exposure_ms == 15.0 and a.step_wavy == 0.85
    a = build_parser().parse_args(["--out", "x", "--speeds-m-per-min", "0, 2.5"])
    assert parse_speeds(a.speeds_m_per_min) == [0.0, 2.5]


def test_gauss_sigma0_identity_copy():
    v = np.random.default_rng(1).random((5, 9, 9)).astype(np.float32)
    out = gauss_blur_yx(v, 0.0)
    np.testing.assert_array_equal(out, v)
    assert out is not v


def test_gauss_constant_interior_and_mass():
    sig = 1.5
    v = np.full((3, 41, 41), 2.0, dtype=np.float32)
    out = gauss_blur_yx(v, sig)
    np.testing.assert_allclose(out[:, 10:31, 10:31], 2.0, atol=1e-5)
    d = np.zeros((3, 41, 41))
    d[:, 20, 20] = 1.0
    o = gauss_blur_yx(d, sig)
    assert o[1].sum() == pytest.approx(1.0, abs=1e-6)


def test_gauss_delta_variance_and_no_axis0_blur():
    sig = 3.0
    d = np.zeros((4, 81, 81))
    d[1, 40, 40] = 1.0
    o = gauss_blur_yx(d, sig)
    assert o[0].sum() == 0.0 and o[2].sum() == 0.0 and o[3].sum() == 0.0
    sl = o[1]
    idx = np.arange(81) - 40
    p_y = sl.sum(axis=1)
    p_x = sl.sum(axis=0)
    for p in (p_y, p_x):
        p = p / p.sum()
        var = float((p * idx**2).sum())
        assert var == pytest.approx(sig**2, rel=0.02)


def test_parser_jitter_args():
    a = build_parser().parse_args(["--out", "x"])
    assert parse_sigmas(a.jitter_sigmas_um) == []
    assert a.jitter_speed_m_per_min == 0.0
    a = build_parser().parse_args(
        ["--out", "x", "--jitter-sigmas-um", "0,1, 2.5", "--jitter-speed-m-per-min", "0.4"]
    )
    assert parse_sigmas(a.jitter_sigmas_um) == [0.0, 1.0, 2.5]
    assert a.jitter_speed_m_per_min == 0.4
