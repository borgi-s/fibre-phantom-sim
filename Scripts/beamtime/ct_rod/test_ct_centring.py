import math, os, numpy as np, pytest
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


def test_face_edge_single_transition():
    v = np.ones(256); v[140:] = 0.3
    assert cc.face_edge(v) == pytest.approx(139.5, abs=0.1)

def test_face_edge_raises_without_or_with_two_transitions():
    with pytest.raises(ValueError): cc.face_edge(np.ones(256))
    v = np.ones(256); v[60:120] = 0.3
    with pytest.raises(ValueError): cc.face_edge(v)

def test_shift_and_m():
    p = bar_profile(0, 0, 0, 0)
    q = np.interp(np.arange(256) - 28.73, np.arange(256), p)
    s = cc.image_shift_px(p, q)
    assert s == pytest.approx(28.73, abs=0.1)
    assert cc.m_from_shift(s, 0.200) == pytest.approx(7.9, rel=0.005)

def test_zs_scale():
    assert cc.zs_scale(100.0, 100.0 + 0.5 * 7.9 / 0.055, 0.5) == pytest.approx(1.0, abs=1e-6)

def test_transmission_and_profile():
    img = np.full((256, 256), 500.0); flat = np.full((256, 256), 1000.0); flat[0, 0] = 0
    T = cc.transmission(img, flat, 10.0, 10.0)
    assert np.isnan(T[0, 0]) and T[5, 5] == pytest.approx(0.5)
    assert cc.horiz_profile(T, (100, 156), 0).shape == (256,)
    assert cc.horiz_profile(T, (100, 156), 1).shape == (256,)

def _write_set(tmp_path, angles, phi=15, off=(0.03, -0.02), **kw):
    flat = tmp_path / "CFlat_e10s_26_11_13_10_00_00_Event.txt"
    np.savetxt(flat, np.full((256, 256), 1000, dtype=np.int64), fmt="%d")
    imgs = []
    for k, t in enumerate(angles):
        p = tmp_path / f"Ctr_a{t:03d}_e10s_26_11_13_10_01_{k:02d}_Event.txt"
        prof = bar_profile(t, phi, *off, **kw)
        np.savetxt(p, np.rint(1000 * np.tile(prof[:, None], (1, 256))).astype(np.int64), fmt="%d")
        imgs.append((t, p))
    return flat, imgs

def _args(flat, imgs, *extra):
    return ["centre", "--flat", str(flat), *sum((["--img", f"{t}:{p}"] for t, p in imgs), []), *extra]

def test_cli_centre_on_synthetic_files(tmp_path, capsys):
    flat, imgs = _write_set(tmp_path, range(0, 360, 45))
    assert cc.main(_args(flat, imgs)) == 0
    out = capsys.readouterr().out
    assert "phi" in out and "ys move" in out and "FAIL" not in out
    assert "phi: 15." in out or "phi: 14.9" in out

def test_cli_centre_four_views_no_phi(tmp_path, capsys):
    flat, imgs = _write_set(tmp_path, (0, 90, 180, 270))
    assert cc.main(_args(flat, imgs)) == 0
    out = capsys.readouterr().out
    assert "ys move" in out and "needs the 45 deg views" in out

def test_cli_isolated_mode_subprocess(tmp_path):
    import subprocess, sys, os
    flat, imgs = _write_set(tmp_path, (0, 90, 180, 270))
    script = os.path.join(os.path.dirname(cc.__file__), "ct_centring.py")
    r = subprocess.run([sys.executable, "-I", script, *_args(flat, imgs)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "ys move" in r.stdout

def test_cli_ystep_and_face_and_zscale(tmp_path, capsys):
    flat, imgs = _write_set(tmp_path, (0, 0), phi=0, off=(0, 0))
    a = imgs[0][1]
    p = bar_profile(0, 0, 0, 0)
    q = np.interp(np.arange(256) - 28.73, np.arange(256), p)
    b = tmp_path / "Sh_e10s_26_11_13_10_02_00_Event.txt"
    np.savetxt(b, np.rint(1000 * np.tile(q[:, None], (1, 256))).astype(np.int64), fmt="%d")
    assert cc.main(["ystep", "--flat", str(flat), "--a", str(a), "--b", str(b), "--dys", "0.2"]) == 0
    out = capsys.readouterr().out
    assert "moved axis: 0" in out and "M = 7.9" in out
    # face: bar occupies top rows along axis 1 (vertical), step at row 140
    def face_file(name, row):
        im = np.full((256, 256), 1000); im[:, row:] = 300
        f = tmp_path / name
        np.savetxt(f, im, fmt="%d")
        return f
    fa, fb = face_file("Fa_e10s_26_11_13_10_03_00_Event.txt", 100), face_file("Fb_e10s_26_11_13_10_03_01_Event.txt", 100 + 55)
    assert cc.main(["face", "--flat", str(flat), "--img", str(fa)]) == 0
    assert "99.50" in capsys.readouterr().out
    dz = 55 * 0.055 / 7.9
    assert cc.main(["zscale", "--flat", str(flat), "--a", str(fa), "--b", str(fb), "--dzs", f"{dz}"]) == 0
    assert "1.0000" in capsys.readouterr().out


def test_transmission_different_exposures():
    img = np.full((256, 256), 500.0); flat = np.full((256, 256), 1000.0)
    assert cc.transmission(img, flat, 5.0, 10.0)[3, 3] == pytest.approx(1.0)
    assert cc.transmission(img, flat, 10.0, 5.0)[3, 3] == pytest.approx(0.25)

def test_horiz_profile_nan_row_and_hot_pixel():
    T = np.full((256, 256), 0.5); T[5, :] = np.nan; T[7, 120] = 50.0
    for ax, Tx in ((0, T), (1, T.T)):
        pr = cc.horiz_profile(Tx, (100, 156), ax)
        assert np.isnan(pr[5]) and pr[7] == pytest.approx(0.5) and pr[6] == pytest.approx(0.5)

def test_cli_centre_truncated_prints_trunc_fail(tmp_path, capsys):
    flat, imgs = _write_set(tmp_path, (0, 90, 180, 270), off=(0.30, 0.0))
    assert cc.main(_args(flat, imgs)) == 1
    out = capsys.readouterr().out
    assert "TRUNC" in out and "FAIL" in out
    assert "offsets unavailable (truncated view at" in out
    assert "nan" not in out.lower() and "screw offsets" not in out

def test_cli_ys_sign_flips_move(tmp_path, capsys):
    flat, imgs = _write_set(tmp_path, (0, 90, 180, 270), axis_px=117.5)
    def ys(*extra):
        cc.main(_args(flat, imgs, *extra))
        line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("ys move")][0]
        return float(line.split(":")[1].split()[0])
    p, n = ys(), ys("--ys-sign", "-1")
    assert p == pytest.approx(10 * 0.055 / 7.9, abs=0.002) and n == pytest.approx(-p)

def test_negative_image_shift():
    p = bar_profile(0, 0, 0, 0)
    q = np.interp(np.arange(256) + 28.73, np.arange(256), p)
    assert cc.image_shift_px(p, q) == pytest.approx(-28.73, abs=0.1)

def _noisy(p, rng, F=600, nrow=56):
    """Band profile from Poisson image and Poisson flat (F counts per pixel in air)."""
    img = rng.poisson(F * np.tile(p[:, None], (1, nrow)))
    flat = rng.poisson(F * np.ones((256, nrow)))
    return cc.horiz_profile(cc.transmission(img, flat, 10.0, 10.0), (0, nrow), 0)

@pytest.mark.parametrize("theta", [23.0 + 40.64, 0.0])     # diagonal view, theta 0
def test_edges_poisson_noise(theta):
    p = bar_profile(theta, 23.0, 0, 0, mu_per_mm=0.4)
    l0, r0 = cc.bar_edges(p)
    rng = np.random.default_rng(20261120)
    e = np.array([cc.bar_edges(_noisy(p, rng)) for _ in range(150)])
    assert not np.isnan(e).any()
    assert np.std(e[:, 0] - l0) < 1.5 and np.std(e[:, 1] - r0) < 1.5
    assert np.std(e.mean(axis=1) - (l0 + r0) / 2) < 1.0

@pytest.mark.parametrize("drift", [-0.03, 0.03])
@pytest.mark.parametrize("mu", [0.4, 1.2])
@pytest.mark.parametrize("theta", [23.0 + 40.64, 0.0])
def test_edges_ignore_brightness_drift(theta, mu, drift):
    p = bar_profile(theta, 23.0, 0, 0, mu_per_mm=mu)
    l0, r0 = cc.bar_edges(p)
    i = cc.bar_edges_info(p * (1 + drift))
    assert i["left"] == pytest.approx(l0, abs=0.5) and i["right"] == pytest.approx(r0, abs=0.5)
    assert i["air_T"] == pytest.approx(1 + drift, abs=1e-3)

def test_edges_one_nan_sample_interpolated():
    p = bar_profile(30, 0, 0, 0)
    l0, r0 = cc.bar_edges(p)
    q = p.copy(); q[200] = np.nan
    with pytest.warns(UserWarning, match="interpolated 1"):
        l, r = cc.bar_edges(q)
    assert l == pytest.approx(l0, abs=0.1) and r == pytest.approx(r0, abs=0.1)
    q[100:110] = np.nan
    with pytest.warns(UserWarning, match="NaN run"):
        assert all(math.isnan(x) for x in cc.bar_edges(q))

def test_air_only_profile_no_contrast():
    rng = np.random.default_rng(5)
    for _ in range(5):
        i = cc.bar_edges_info(_noisy(np.ones(256), rng))
        assert math.isnan(i["left"]) and math.isnan(i["right"])
        assert i["flag"] == "no bar contrast"

def test_cli_centre_flags_suspect_width(tmp_path, capsys):
    flat, imgs = _write_set(tmp_path, range(0, 360, 45), off=(0, 0))
    cc.main(_args(flat, imgs))
    assert "SUSPECT" not in capsys.readouterr().out
    cc.main(_args(flat, imgs, "--m", "6.0"))        # wrong M: widths look too large
    out = capsys.readouterr().out
    assert "SUSPECT" in out and "beam hardening" in out and "air_T" in out

def test_cli_centre_copyable_moves(tmp_path, capsys):
    import re
    flat, imgs = _write_set(tmp_path, range(0, 360, 45), off=(0.010, -0.005), axis_px=122.5)
    cc.main(_args(flat, imgs))
    out = capsys.readouterr().out
    assert re.search(r"ys move: \+0\.0348 mm .*umvr ys \+0\.0348", out)
    ma = re.search(r"a = screw sideways at tzs 0: bar centre ([+-][\d.]+) um toward higher "
                   r"column; move it ([+-][\d.]+) um", out)
    mb = re.search(r"b = screw sideways at tzs 90: bar centre ([+-][\d.]+) um toward higher "
                   r"column; move it ([+-][\d.]+) um", out)
    assert float(ma[1]) == pytest.approx(10.0, abs=1.0) and float(ma[2]) == -float(ma[1])
    assert float(mb[1]) == pytest.approx(-5.0, abs=1.0) and float(mb[2]) == -float(mb[1])
    assert re.search(r"equal worst margins .*umvr ys [+-]\d\.\d{4}", out)

def _vertex_width(theta, phi, cham):
    a, b = cc.BAR_A_MM / 2, cc.BAR_B_MM / 2
    pts = np.array([(a, b), (-a, b), (-a, -b), (a - cham, -b), (a, -b + cham)])
    al = np.deg2rad(theta - phi)
    x = pts[:, 0] * np.cos(al) - pts[:, 1] * np.sin(al)
    return x.max() - x.min()

@pytest.mark.parametrize("cham", [0.1, 0.2])
@pytest.mark.parametrize("phi", [12.0, 63.0])
def test_cli_chamfer_widest_angles_contained(tmp_path, capsys, phi, cham):
    flat, imgs = _write_set(tmp_path, range(0, 360, 45), phi=phi, off=(0, 0),
                            mu_per_mm=0.8, chamfer_mm=cham)
    cc.main(_args(flat, imgs))
    out = capsys.readouterr().out
    line = [l for l in out.splitlines() if l.startswith("widest angles")][0]
    rec = np.array([float(x) for x in line.split(":")[1].split(",")])
    th = np.arange(0.0, 180.0, 0.02)
    best = th[np.argmax([_vertex_width(t, phi, cham) for t in th])]
    d = np.abs((rec - best + 90.0) % 180.0 - 90.0)
    assert d.min() < 1.5, (best, rec, out)

def _write_profile(path, prof):
    np.savetxt(path, np.rint(1000 * np.tile(prof[:, None], (1, 256))).astype(np.int64), fmt="%d")

@pytest.mark.parametrize("dys", [0.2, -0.2])
def test_cli_ystep_edges_face_on_off_centre(tmp_path, capsys, dys):
    flat, _ = _write_set(tmp_path, ())
    dpx = 0.2 * 7.9 / 0.055 * np.sign(dys)
    a, b = tmp_path / "Ya_e10s_26_11_13_10_02_00_Event.txt", tmp_path / "Yb_e10s_26_11_13_10_02_01_Event.txt"
    # bar face-on and narrowest (b = 156.6 px across the beam) at tzs 0, axis 10 px off
    _write_profile(a, bar_profile(0, 90, 0, 0, axis_px=137.5, mu_per_mm=0.4))
    _write_profile(b, bar_profile(0, 90, 0, 0, axis_px=137.5 + dpx, mu_per_mm=0.4))
    assert cc.main(["ystep", "--flat", str(flat), "--a", str(a), "--b", str(b), "--dys", str(dys)]) == 0
    out = capsys.readouterr().out
    m = float([l for l in out.splitlines() if l.startswith("M = ")][0].split("=")[1])
    assert m == pytest.approx(7.9, rel=0.005)
    assert f"use: centre --horiz-axis 0 --ys-sign +1 --m {m:.3f}" in out

def test_cli_ystep_diagonal_off_centre_refuses_m(tmp_path, capsys):
    flat, _ = _write_set(tmp_path, ())
    dpx = 0.2 * 7.9 / 0.055
    a, b = tmp_path / "Ya_e10s_26_11_13_10_02_00_Event.txt", tmp_path / "Yb_e10s_26_11_13_10_02_01_Event.txt"
    _write_profile(a, bar_profile(0, -40.64, 0, 0, axis_px=137.5, mu_per_mm=0.4))
    _write_profile(b, bar_profile(0, -40.64, 0, 0, axis_px=137.5 + dpx, mu_per_mm=0.4))
    assert cc.main(["ystep", "--flat", str(flat), "--a", str(a), "--b", str(b), "--dys", "0.2"]) == 1
    out = capsys.readouterr().out
    assert "WARNING" in out and "M = " not in out and "use: centre" not in out

def test_cli_face_prints_offset_from_centre_row(tmp_path, capsys):
    flat, _ = _write_set(tmp_path, ())
    im = np.full((256, 256), 1000); im[:, 100:] = 300
    f = tmp_path / "Fa_e10s_26_11_13_10_03_00_Event.txt"
    np.savetxt(f, im, fmt="%d")
    cc.main(["face", "--flat", str(flat), "--img", str(f)])
    out = capsys.readouterr().out
    assert f"= {(99.5 - 127.5) * 0.055 / 7.9:+.4f} mm from the centre row" in out
    assert "zscale" in out

def _shoulder_profile(kind, l0=40.0, r0=210.0, amax=0.5):
    """Bar attenuation lower next to the right edge than the left one (as on real views).

    "decay6"/"decay5": trapezoid (20 / 10 px ramps) times a linear decay from 1 at l0 to
    0.6 / 0.5 at r0; "step": 20 px ramp up to a 10 px shoulder at 0.58 a_max, then a 15 px
    rise to a_max (the global-level window used to overshoot this by ~2 px)."""
    x = np.arange(256, dtype=float)
    if kind == "step":
        a = np.interp(x, [l0, l0 + 20, r0 - 45, r0 - 30, r0 - 20, r0],
                      [0, amax, amax, 0.58 * amax, 0.58 * amax, 0], left=0, right=0)
        return np.exp(-a)
    ramp, low = (20.0, 0.6) if kind == "decay6" else (10.0, 0.5)
    trap = amax * np.clip(np.minimum(x - l0, r0 - x) / ramp, 0.0, 1.0)
    return np.exp(-trap * (1.0 + (low - 1.0) * (x - l0) / (r0 - l0)))

@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("kind", ["decay6", "decay5", "step"])
def test_edges_asymmetric_shoulder(kind, flip):
    p = _shoulder_profile(kind)
    i = cc.bar_edges_info(p[::-1] if flip else p)
    l, r = (255 - i["right"], 255 - i["left"]) if flip else (i["left"], i["right"])
    assert l == pytest.approx(40.0, abs=1.0) and r == pytest.approx(210.0, abs=1.0)
    assert not i["uncertain_left"] and not i["uncertain_right"]

def test_cli_centre_prints_edge_uncertain(tmp_path, capsys, monkeypatch):
    flat, imgs = _write_set(tmp_path, (0, 90, 180, 270))
    real = cc.bar_edges_info
    monkeypatch.setattr(cc, "bar_edges_info", lambda p: {**real(p), "uncertain_right": True})
    cc.main(_args(flat, imgs))
    out = capsys.readouterr().out
    assert "EDGE?(R)" in out and "ramp window" in out and "ys move" in out

REAL_DIR = (r"C:\Users\borgi\AppData\Local\Temp\claude\c86f349b9c746c89"
            r"\3491cfe5-266f-4de3-aa08-0902863d4253\scratchpad\data_261120_test_001\261120_test_000")
REAL_IMG = os.path.join(REAL_DIR, "Ctr_a000_e10s_26_11_20_10_51_43_Event.txt")
REAL_FLAT = os.path.join(REAL_DIR, "CtrlFlat_e10s_26_11_20_10_21_12_Event.txt")

@pytest.mark.skipif(not (os.path.exists(REAL_IMG) and os.path.exists(REAL_FLAT)),
                    reason="real 2026-11-20 CT rod data not available")
def test_real_view_tzs0_edges():
    T = cc.transmission(cc.read_event(REAL_IMG), cc.read_event(REAL_FLAT), 10.0, 10.0)
    i = cc.bar_edges_info(cc.horiz_profile(T, (20, 170), 0))
    assert 33.0 <= i["left"] <= 36.5 and 221.0 <= i["right"] <= 225.0, i

def test_ystep_no_shift_warns(tmp_path, capsys):
    flat, imgs = _write_set(tmp_path, (0, 0), phi=0, off=(0, 0))
    assert cc.main(["ystep", "--flat", str(flat), "--a", str(imgs[0][1]), "--b", str(imgs[1][1]),
                    "--dys", "0.2"]) == 0
    out = capsys.readouterr().out
    assert "no shift detected" in out and "moved axis" not in out
