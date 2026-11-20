import math, numpy as np, pytest
import ct_centring as cc
from synth import bar_profile

PX_UM = 55.0 / 7.9

def test_edges_centred_bar_face_on():
    p = bar_profile(0, 0, 0, 0)
    l, r = cc.bar_edges(p)
    assert (r - l) * PX_UM / 1000 == pytest.approx(1.27, abs=0.01)
    assert (l + r) / 2 == pytest.approx(127.5, abs=0.2)

def test_edges_ignore_phase_fringe():
    l0, r0 = cc.bar_edges(bar_profile(30, 0, 0, 0))
    l1, r1 = cc.bar_edges(bar_profile(30, 0, 0, 0, fringe=0.3))
    assert l1 == pytest.approx(l0, abs=0.3) and r1 == pytest.approx(r0, abs=0.3)

def test_truncated_edge_is_nan_and_fails_margin():
    p = bar_profile(40.64, 0, 0.10, 0)          # diagonal view, 100 um off
    l, r = cc.bar_edges(p)
    assert math.isnan(l) or math.isnan(r)
    assert not cc.margins_ok(l, r)

def test_concentric_offsets_recover_offset():
    a, b = 0.030, -0.020                         # mm
    c = {t: sum(cc.bar_edges(bar_profile(t, 15, a, b))) / 2 for t in (0, 90, 180, 270)}
    o = cc.concentric_offsets(c)
    assert o["s_a_um"] == pytest.approx(30, abs=1.5)
    assert o["s_b_um"] == pytest.approx(-20, abs=1.5)   # sign convention fixed by synth.py docstring
    assert o["axis_px"] == pytest.approx(127.5, abs=0.2)

def test_angles_normalised_mod_360():
    c = {0: 130.0, 90: 127.5, 180: 125.0, 270: 127.5}
    c2 = {360: 130.0, -270: 127.5, 180: 125.0, 270: 127.5}
    assert cc.concentric_offsets(c) == cc.concentric_offsets(c2)

def test_ys_correction_sign_and_scale():
    assert cc.ys_correction_mm(127.5 - 28.73) == pytest.approx(0.200, abs=0.002)
    assert cc.ys_correction_mm(127.5 - 28.73, ys_sign=-1) == pytest.approx(-0.200, abs=0.002)

@pytest.mark.parametrize("phi", [12.0, -12.0 % 180, 63.0, 140.0])
def test_fit_orientation_eight_views(phi):
    w = {}
    for t in range(0, 360, 45):
        l, r = cc.bar_edges(bar_profile(t, phi, 0, 0))
        w[t] = r - l
    assert cc.fit_orientation(w) == pytest.approx(phi, abs=0.5)

@pytest.mark.parametrize("mu", [0.8, 2.0])
@pytest.mark.parametrize("phi", [12.0, 63.0, 140.0])
def test_fit_orientation_independent_of_mu(phi, mu):
    w = {}
    for t in range(0, 360, 45):
        l, r = cc.bar_edges(bar_profile(t, phi, 0, 0, mu_per_mm=mu))
        w[t] = r - l
    assert cc.fit_orientation(w) == pytest.approx(phi, abs=0.5)

def test_fit_orientation_four_views_raises():
    with pytest.raises(ValueError):
        cc.fit_orientation({0: 200.0, 90: 190.0, 180: 200.0, 270: 190.0})

def test_widest_angles():
    assert cc.widest_angles(0.0) == pytest.approx([40.64, 139.36, 220.64, 319.36], abs=0.01)

def test_margins_with_dither():
    assert cc.fov_margins(5.5, 250.0) == pytest.approx((4.0, 3.5))
    assert cc.margins_ok(5.5, 250.0)
    assert not cc.margins_ok(3.0, 250.0)


def test_fit_orientation_rejects_nan_width():
    w = {t: 200.0 for t in range(0, 360, 45)}
    w[45] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        cc.fit_orientation(w)

def test_concentric_offsets_m_kwarg_and_near_360():
    c = {359.9999999: 130.0, 90: 127.5, 180: 125.0, 270: 127.5}
    o = cc.concentric_offsets(c, m=5.0)
    assert o["s_a_um"] == pytest.approx(2.5 * 55.0 / 5.0)

def test_concentric_offsets_missing_angle_raises():
    with pytest.raises(ValueError, match="90"):
        cc.concentric_offsets({0: 1.0, 180: 1.0, 270: 1.0})

def test_concentric_offsets_duplicate_angle_raises():
    with pytest.raises(ValueError, match="duplicate"):
        cc.concentric_offsets({0: 1.0, 360: 2.0, 90: 1.0, 180: 1.0, 270: 1.0})
