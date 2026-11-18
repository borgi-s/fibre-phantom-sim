"""Model-free tests on the reduced run-3 T(L) data (bins from b03_reduce.py).

1. Pooled -ln T vs L (side-wall-exit rays, all views / volumes; end-face-exit rays near 30 mm apart).
2. Single-mu fits (through the origin, and with offset), local slopes d(-ln T)/dL.
3. Position dependence at equal L: (a) joint regression of the per-cell residual about one pooled curve on
   geometric error terms (bar tilt, lateral shift, outline dilation, depth shift, length; each g'(L) dL/dp) and
   on position terms theta_z * L, theta_z * L^2 (spectral, vanish at L = 0), theta_y * (L, L^2) as control,
   theta_z * 1 (normalisation check); (b) mirror pairs in z (flux-gradient axis) and y (control), all rays and
   low-wall-sensitivity rays only.
4. Energy proxy: ToT/hit of projection over flat vs L; glass equivalent of the flat-grid ToT/hit gradient.
5. Air rays per view: P/F and ToT/hit ratio.
6. Pixel-pattern test: per-pixel flat pattern change across the grid vs the per-pixel pattern of glass hardening.
"""
import json
import os

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.environ.get("ROD261113_ROOT", os.getcwd())
OUT = os.path.join(ROOT, "beam_hardening")
RED = os.path.join(OUT, "red")
FIG = os.path.join(OUT, "figs")
NPY = os.path.join(ROOT, "npy")
B = dict(np.load(os.path.join(RED, "bins.npz")))
AIR = dict(np.load(os.path.join(RED, "air.npz")))
FM = dict(np.load(os.path.join(RED, "flatmaps.npz")))
edges = B["edges"]
NB = len(edges) - 1
Lc = 0.5 * (edges[1:] + edges[:-1])
svec = np.array([120 / 60 * 0.99849, 90 / 60 * 0.99737, 90 / 60 * 1.00008, 90 / 60 * 1.00213])
res = {}
thz, thy = FM["thz"], FM["thy"]


def S(key, sens=None):
    """bins summed over the sens-class axis (or one class): shape (4, 21, 21, NB, 2)."""
    x = B[key]
    return x.sum(-1) if sens is None else x[..., sens]


def pooled(cls, vols=slice(None), sens=None):
    n = S("n", sens)[vols, ..., cls].reshape(-1, NB).sum(0)
    P = S("sumP", sens)[vols, ..., cls].reshape(-1, NB).sum(0)
    Fs = S("sumF", sens)[vols, ..., cls].reshape(-1, NB).sum(0)
    L = S("sumL", sens)[vols, ..., cls].reshape(-1, NB).sum(0) / np.maximum(n, 1)
    PT = S("sumPT", sens)[vols, ..., cls].reshape(-1, NB).sum(0)
    FT = S("sumFT", sens)[vols, ..., cls].reshape(-1, NB).sum(0)
    Fr = S("sumPraw_F", sens)[vols, ..., cls].reshape(-1, NB).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = -np.log(P / Fs)
        RH = (PT / P) / (FT / Fr)
    return dict(N=n, L=L, a=a, RH=RH, P=P, Fs=Fs)


side, end = pooled(0), pooled(1)
ok, okE = side["N"] > 2000, end["N"] > 2000
res["side_L_range_mm"] = [float(side["L"][ok].min()), float(side["L"][ok].max())]
res["n_rays_side"] = float(side["N"].sum())
res["n_rays_end"] = float(end["N"].sum())

# --- single-mu fits ----------------------------------------------------------------------------------
L, a, w = side["L"][ok], side["a"][ok], side["N"][ok]
mu0 = np.sum(w * a * L) / np.sum(w * L * L)
A1 = np.stack([np.ones_like(L), L], 1)
c1, *_ = np.linalg.lstsq(A1 * np.sqrt(w)[:, None], a * np.sqrt(w), rcond=None)
res["single_mu_through_origin"] = {"mu_per_mm": float(mu0),
                                   "rms_resid_side": float(np.sqrt(np.average((a - mu0 * L) ** 2, weights=w))),
                                   "pred_a30": float(mu0 * 30), "meas_a_end30": None}
res["single_mu_with_offset"] = {"c": float(c1[0]), "mu_per_mm": float(c1[1]),
                                "rms_resid_side": float(np.sqrt(np.average((a - A1 @ c1) ** 2, weights=w)))}
for lo, hi in ((2, 3), (3, 5), (5, 8), (8, 12), (12, 16)):
    m = (L >= lo) & (L < hi)
    if m.sum() >= 3:
        res[f"local_slope_{lo}_{hi}"] = float(np.polyfit(L[m], a[m], 1, w=np.sqrt(w[m]))[0])
# end-face exit, central-ish rays (L 29.5..31)
mE = okE & (end["L"] > 29.0)
aE30 = float(-np.log(end["P"][mE].sum() / end["Fs"][mE].sum()))
LE30 = float(np.average(end["L"][mE], weights=end["N"][mE]))
res["end_exit_L29plus"] = {"L_mean": LE30, "a": aE30, "T": float(np.exp(-aE30)), "n": float(end["N"][mE].sum())}
res["single_mu_through_origin"]["meas_a_end30"] = aE30
res["slope_16_to_30_chord"] = None


# --- reference curve: K = 3 exponential mixture, c0 bounded to +-0.05 ----------------------------------
def g3(p, L):
    c0 = p[0]
    ww = np.exp(np.concatenate([[0.0], p[1:3]]))
    ww = ww / ww.sum()
    mu = np.log1p(np.exp(p[3:6]))
    return c0 - np.log(np.sum(ww[None] * np.exp(-mu[None] * np.atleast_1d(L)[:, None]), 1))


Lall = np.concatenate([side["L"][ok], end["L"][mE]])
aall = np.concatenate([side["a"][ok], end["a"][mE]])
wall = np.concatenate([np.minimum(side["N"][ok], 2e5), np.minimum(end["N"][mE], 2e5)])
best = None
for m3 in ((0.02, 0.1, 0.4), (0.03, 0.15, 0.8), (0.01, 0.08, 0.3)):
    p0 = np.array([0.0, 0.0, 0.0, *np.log(np.expm1(m3))])
    sol = least_squares(lambda p: (g3(p, Lall) - aall) * np.sqrt(wall / wall.max()), p0,
                        bounds=([-0.05, -20, -20, -20, -20, -20], [0.05, 20, 20, 5, 5, 5]))
    if best is None or sol.cost < best.cost:
        best = sol
pref = best.x
gref = lambda x: g3(pref, x)  # noqa: E731
dg = lambda x: (gref(np.asarray(x) + 1e-3) - gref(np.asarray(x) - 1e-3)) / 2e-3  # noqa: E731
ww_ = np.exp(np.concatenate([[0.0], pref[1:3]]))
res["ref_curve_K3"] = {"c0": float(pref[0]), "w": (ww_ / ww_.sum()).tolist(), "mu": np.log1p(np.exp(pref[3:6])).tolist(),
                       "g_at": {str(x): float(gref(float(x))[0]) for x in (0, 1, 2, 3, 6, 10, 16, 20, 30)},
                       "slope_at": {str(x): float(dg(float(x))[0]) for x in (0.5, 2, 6, 10, 16, 20, 30)},
                       "rms_resid_side": float(np.sqrt(np.average((gref(L) - a) ** 2, weights=w)))}

pervol = {}
for vi, v in enumerate(("V0", "V1", "V2", "V3")):
    pv, pe = pooled(0, slice(vi, vi + 1)), pooled(1, slice(vi, vi + 1))
    okv = pv["N"] > 500
    pervol[v] = (pv, okv, pe)
    r = pv["a"][okv] - gref(pv["L"][okv])
    res[f"{v}_side_resid_vs_ref"] = {"mean": float(np.average(r, weights=pv["N"][okv])),
                                     "rms": float(np.sqrt(np.average(r ** 2, weights=pv["N"][okv])))}
    me = (pe["N"] > 500) & (pe["L"] > 29)
    if me.any():
        res[f"{v}_end_L29plus"] = {"L": float(np.average(pe["L"][me], weights=pe["N"][me])),
                                   "a": float(-np.log(pe["P"][me].sum() / pe["Fs"][me].sum()))}

# --- joint regression: geometry + position terms --------------------------------------------------
n6 = B["n"]
cell = n6 > 30
Lcell = B["sumL"] / np.maximum(n6, 1)
acell = -np.log(np.maximum(B["sumP"], 1e-9) / np.maximum(B["sumF"], 1e-9))
r = acell - gref(Lcell.ravel()).reshape(Lcell.shape)
gp = dg(Lcell.ravel()).reshape(Lcell.shape)
VV, ZZ, YY = np.meshgrid(np.arange(4), np.arange(21), np.arange(21), indexing="ij")
shp = n6.shape
bc = lambda x: np.broadcast_to(x[..., None, None, None], shp)  # noqa: E731
TZ, TY, VI = bc(thz[ZZ, YY]), bc(thy[ZZ, YY]), bc(VV)
EX = np.broadcast_to(np.arange(2)[None, None, None, None, :, None], shp)
cols, names = [], []


def add(x, nm):
    cols.append(x[cell])
    names.append(nm)


# geometric terms that are odd in the view angle (can mimic a theta_z-linear spectral effect): bar tilt and
# lateral shift, common to all volumes (the cross-volume shifts measured < 6.3 um); even terms (width, depth,
# length) are absorbed by per-volume constants and the |theta| L terms
for k in ("d_tz", "d_ty", "d_oz", "d_oy"):
    add(gp * B[k] / np.maximum(n6, 1), k)
for vi in range(4):
    add((VI == vi).astype(float), f"const_V{vi}")
add(TZ * 1.0, "thz_const")
add(TY * 1.0, "thy_const")
add(TZ * Lcell / 10, "thz_L10")
add(TZ * (Lcell / 10) ** 2, "thz_L10sq")
add(TY * Lcell / 10, "thy_L10")
add(TY * (Lcell / 10) ** 2, "thy_L10sq")
add(np.abs(TZ) * Lcell / 10, "absthz_L10")
add(np.abs(TY) * Lcell / 10, "absthy_L10")
X = np.stack(cols, 1)
y = r[cell]
wt = np.minimum(n6[cell], 3000.0)
sw = np.sqrt(wt)
coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
resid = y - X @ coef
# coefficient uncertainty from the weighted residual scatter, inflated for correlated cells (one view ~ 30 bins)
dof = len(y) - len(coef)
s2 = np.sum(wt * resid ** 2) / dof
cov = s2 * np.linalg.inv((X * wt[:, None]).T @ X)
se = np.sqrt(np.diag(cov))
infl = np.sqrt(len(y) / (4 * 441))
co = dict(zip(names, map(float, coef)))
res["joint_regression"] = {"coef": co, "se_naive": dict(zip(names, map(float, se))),
                           "se_view_inflated": dict(zip(names, map(float, se * infl))),
                           "rms_before": float(np.sqrt(np.average(y ** 2, weights=wt))),
                           "rms_after": float(np.sqrt(np.average(resid ** 2, weights=wt))), "n_cells": int(len(y)),
                           "units": "d_tz/d_ty: rad of bar tilt; d_oz/d_oy/d_dil/d_dz/d_len: mm; thz/thy terms: per deg"}
geo = {"tilt_about_y_deg (dX/dZ)": float(np.degrees(co["d_tz"])), "tilt_about_x_deg (dY/dZ)": float(np.degrees(co["d_ty"])),
       "shift_z_um": 1e3 * co["d_oz"], "shift_y_um": 1e3 * co["d_oy"]}
res["joint_regression"]["geometry"] = geo


def pos_effect(L, th, ax="z"):
    return th * (co[f"th{ax}_L10"] * L / 10 + co[f"th{ax}_L10sq"] * (L / 10) ** 2)


res["joint_regression"]["delta_a_theta-9.6_minus_+9.6"] = {
    "z": {str(x): float(pos_effect(x, -9.6) - pos_effect(x, 9.6)) for x in (3, 6, 10, 16, 30)},
    "y": {str(x): float(pos_effect(x, -9.6, "y") - pos_effect(x, 9.6, "y")) for x in (3, 6, 10, 16, 30)},
    "note": "L > 16 mm is extrapolated (side-exit data stop near 16 mm; theta_z = 0 views carry the long rays)"}
# same regression without the geometric terms, for comparison
keep = [i for i, nm in enumerate(names) if nm.startswith(("const", "th", "abs"))]
c2, *_ = np.linalg.lstsq(X[:, keep] * sw[:, None], y * sw, rcond=None)
co2 = dict(zip([names[i] for i in keep], map(float, c2)))
res["regression_no_geometry"] = {k: v for k, v in co2.items() if k.startswith("th")}
for q in (3, 6, 10, 16):
    res["regression_no_geometry"][f"delta_a_z_-9.6_minus_+9.6_at_{q}"] = float(
        -2 * 9.6 * (co2["thz_L10"] * q / 10 + co2["thz_L10sq"] * (q / 10) ** 2))
    res["regression_no_geometry"][f"delta_a_y_-9.6_minus_+9.6_at_{q}"] = float(
        -2 * 9.6 * (co2["thy_L10"] * q / 10 + co2["thy_L10sq"] * (q / 10) ** 2))
res["joint_regression"]["note"] = ("odd geometric terms (tilt, shift) are nearly collinear with theta_z * L: the joint fit "
                                   "trades a 0.3 deg tilt plus 70 um shift against a larger spectral term; not identifiable, "
                                   "use the flat-only tests and the y control instead")


# --- mirror pairs at equal L ----------------------------------------------------------------------
def mirror(axis, sens=None):
    nn, aa = S("n", sens), -np.log(np.maximum(S("sumP", sens), 1e-9) / np.maximum(S("sumF", sens), 1e-9))
    num = np.zeros(NB)
    den = np.zeros(NB)
    byk = np.zeros((10, 2))
    for k in range(10):
        if axis == "z":
            n1, n2, a1, a2 = nn[:, k], nn[:, 20 - k], aa[:, k], aa[:, 20 - k]
        else:
            n1, n2, a1, a2 = nn[:, :, k], nn[:, :, 20 - k], aa[:, :, k], aa[:, :, 20 - k]
        m = (n1 > 30) & (n2 > 30)
        ww = np.where(m, np.minimum(n1, n2), 0.0)
        d = np.where(m, a1 - a2, 0.0)
        num += (ww * d).sum((0, 1, 3))
        den += ww.sum((0, 1, 3))
        byk[k] = [(ww * d).sum(), ww.sum()]
    return num / np.maximum(den, 1), den, byk[:, 0] / np.maximum(byk[:, 1], 1)


mir = {}
for sens in (None, 0):
    for axis in ("z", "y"):
        mm_, dd_, bk = mirror(axis, sens)
        tag = f"{axis}_{'all' if sens is None else 'lowsens'}"
        mir[tag] = {"overall": float(np.sum(mm_ * dd_) / dd_.sum()),
                    "by_k_angle_deg": {f"{9.6 * (10 - k) / 10:.2f}": float(bk[k]) for k in range(10)},
                    "by_L": {f"{lo}-{hi}": float(np.sum((mm_ * dd_)[(Lc >= lo) & (Lc < hi)]) / max(dd_[(Lc >= lo) & (Lc < hi)].sum(), 1))
                             for lo, hi in ((2, 5), (5, 8), (8, 12), (12, 17), (28, 32))}}
        if sens is None:
            mir[tag + "_curve"] = (mm_, dd_)
res["mirror"] = {k: v for k, v in mir.items() if not k.endswith("_curve")}

# --- energy proxy --------------------------------------------------------------------------------
H = FM["H"]
dlnH_grid = float(np.log(H[0].mean() / H[20].mean()))
okr = ok & np.isfinite(side["RH"])
Ls, lnRH = side["L"][okr], np.log(side["RH"][okr])
o = np.argsort(Ls)
Lx = np.concatenate([[0.0], Ls[o]])
Rx = np.concatenate([[0.0], np.maximum.accumulate(lnRH[o])])
Leq = float(np.interp(dlnH_grid, Rx, Lx))
res["tot_per_hit"] = {"flat_H_centre": float(H[10, 10]), "dlnH_flat_row_iz0_vs_iz20": dlnH_grid,
                      "dlnH_per_deg_z": float(dlnH_grid / 19.2),
                      "lnRH_side_at_L": {str(x): float(np.interp(x, Ls[o], lnRH[o])) for x in (2, 3, 4, 6, 8, 10, 12, 15)},
                      "lnRH_end_L29plus": float(np.log(np.average(end["RH"][mE], weights=end["N"][mE]))),
                      "glass_equiv_mm_iz0_vs_iz20_upper_bound_linear_from_0": Leq,
                      "delta_a_predicted_by_glass_equiv_at_L": {str(x): float(gref(x + Leq)[0] - gref(Leq)[0] - gref(x)[0]) for x in (3, 6, 10, 16, 30)}}

# --- air rays -------------------------------------------------------------------------------------
with np.errstate(divide="ignore", invalid="ignore"):
    Tair = AIR["sumP"] / AIR["sumF"]
    Hair = (AIR["sumPT"] / AIR["sumP"]) / (AIR["sumFT"] / (AIR["sumF"] / svec[:, None, None]))
good_air = AIR["n"] > 200
res["air"] = {"n_rays_median_per_view": float(np.median(AIR["n"])),
              "T_air_median_per_volume": [float(np.median(Tair[v][good_air[v]])) for v in range(4)],
              "T_air_by_iz_mean_over_volumes": [float(np.nanmean(np.where(good_air[:, i], Tair[:, i], np.nan))) for i in range(21)],
              "lnH_air_by_iz_mean_over_volumes": [float(np.nanmean(np.where(good_air[:, i], np.log(Hair[:, i]), np.nan))) for i in range(21)]}

# --- pixel-pattern test ----------------------------------------------------------------------------
PM = dict(np.load(os.path.join(RED, "pixmaps.npz")))
bad = np.load(os.path.join(NPY, "badpix.npy"))
good = ~ndi.binary_dilation(bad, iterations=1)
good[:6] = good[-6:] = False
good[:, :6] = good[:, -6:] = False


def hp(x, m):
    xf = np.where(m, x, 0.0)
    wf = ndi.gaussian_filter(m.astype(float), 2.0)
    return np.where(m, x - ndi.gaussian_filter(xf, 2.0) / np.maximum(wf, 1e-6), 0.0)


F = np.load(os.path.join(NPY, "flats.npy")).astype(np.float64)
with np.errstate(divide="ignore", invalid="ignore"):
    dfz = np.log(F[:5].sum((0, 1)) / F[16:].sum((0, 1)))
    dfy = np.log(F[:, :5].sum((0, 1)) / F[:, 16:].sum((0, 1)))
    dfn = np.log(F[::2].sum((0, 1)) / F[1::2].sum((0, 1)))
mg = good & np.isfinite(dfz) & np.isfinite(dfy)
pat = {}
for li in range(PM["r"].shape[1]):
    ntot = PM["n"][:, li].sum(0)
    m = mg & (ntot > 20)
    if m.sum() < 1000:
        continue
    rr = PM["r"][:, li].sum(0) / np.maximum(ntot, 1)
    x = hp(rr, m)[m]
    hz, hy, hn = hp(dfz, m)[m], hp(dfy, m)[m], hp(dfn, m)[m]
    pervol_maps = [hp(PM["r"][v, li] / np.maximum(PM["n"][v, li], 1), m & (PM["n"][v, li] > 5))[m] for v in range(4)]
    cc = [float(np.corrcoef(pervol_maps[i], pervol_maps[j])[0, 1]) for i in range(4) for j in range(i + 1, 4)]
    pat[f"L_{PM['lcls'][li][0]:g}_{PM['lcls'][li][1]:g}"] = {
        "n_pix": int(m.sum()), "rms_pattern": float(x.std()), "corr_between_volumes": cc,
        "corr_flat_z_lo_vs_hi": float(np.corrcoef(x, hz)[0, 1]), "slope_z": float(np.sum(x * hz) / np.sum(x * x)),
        "corr_flat_y_lo_vs_hi": float(np.corrcoef(x, hy)[0, 1]), "slope_y": float(np.sum(x * hy) / np.sum(x * x)),
        "corr_flat_even_vs_odd_rows": float(np.corrcoef(x, hn)[0, 1]),
        "rms_flat_diff_z": float(hz.std()), "rms_flat_diff_y": float(hy.std())}
res["pixel_pattern"] = pat

json.dump(res, open(os.path.join(OUT, "data_tests.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1))
mzc, dzc = mir["z_all_curve"]
myc, dyc = mir["y_all_curve"]
np.savez(os.path.join(RED, "pooled.npz"), Ls=side["L"], as_=side["a"], Ns=side["N"], Le=end["L"], ae=end["a"],
         Ne=end["N"], RHs=side["RH"], RHe=end["RH"], Lc=Lc, mz=mzc, my=myc, wz=dzc, wy=dyc, pref=pref)

# --- figure -------------------------------------------------------------------------------------------
Lb = S("sumL") / np.maximum(S("n"), 1)
ab = -np.log(np.maximum(S("sumP"), 1e-9) / np.maximum(S("sumF"), 1e-9))
nb = S("n")
fig, ax = plt.subplots(2, 3, figsize=(15, 9))
x = ax[0, 0]
vv, zz, yy, bb = np.nonzero(nb[..., 0] > 200)
sel = np.random.default_rng(0).choice(len(vv), size=min(25000, len(vv)), replace=False)
sc = x.scatter(Lb[vv, zz, yy, bb, 0][sel], ab[vv, zz, yy, bb, 0][sel], c=thz[zz, yy][sel], cmap="coolwarm", s=2,
               alpha=0.5, rasterized=True)
plt.colorbar(sc, ax=x, label="theta_z of view [deg] (flux-gradient axis)")
ve, ze, ye, be = np.nonzero((nb[..., 1] > 200) & (Lb[..., 1] > 29))
x.scatter(Lb[ve, ze, ye, be, 1], ab[ve, ze, ye, be, 1], c="g", s=4, label="end-face exit, L > 29 mm", rasterized=True)
LL = np.linspace(0, 31, 311)
x.plot(LL, gref(LL), "k-", lw=1.5, label="pooled K=3 curve")
x.plot(LL, mu0 * LL, "k--", lw=1, label=f"single mu {mu0:.3f}/mm (through 0)")
x.plot(LL, c1[0] + c1[1] * LL, "k:", lw=1, label=f"single mu + offset {c1[0]:.2f} ({c1[1]:.3f}/mm)")
x.set_xlabel("glass-fibre/epoxy path L [mm]")
x.set_ylabel("-ln T")
x.set_ylim(0, 4)
x.legend(fontsize=7, loc="upper left")
x.set_title("per-view L-bin values, 4 volumes x 441 views", fontsize=9)
x = ax[0, 1]
for v, (pv, okv, pe) in pervol.items():
    x.plot(pv["L"][okv], pv["a"][okv] - gref(pv["L"][okv]), ".-", ms=3, lw=0.8, label=v)
x.axhline(0, color="k", lw=0.5)
x.set_xlabel("L [mm]")
x.set_ylabel("-ln T minus pooled curve")
x.set_ylim(-0.15, 0.15)
x.legend(fontsize=8)
x.set_title("per-volume side-exit curves vs pooled curve", fontsize=9)
x = ax[0, 2]
x.plot(LL, dg(LL), "k-", label="d(-ln T)/dL, pooled curve")
x.axhline(mu0, color="k", ls="--", lw=0.8, label="single-mu fit")
x.axvspan(res["side_L_range_mm"][0], res["side_L_range_mm"][1], color="0.9", label="side-exit data range")
x.set_xlabel("L [mm]")
x.set_ylabel("effective mu [1/mm]")
x.set_yscale("log")
x.legend(fontsize=8)
x.set_title("local attenuation coefficient vs L", fontsize=9)
x = ax[1, 0]
mk = dzc > 3000
x.plot(Lc[mk], mzc[mk], "r.-", label="z mirrors: a(iz) - a(20-iz), iz < 10 (low-flux side minus high)")
mk = dyc > 3000
x.plot(Lc[mk], myc[mk], "b.-", label="y mirrors (no flux gradient, control)")
Lq = np.linspace(0, 17, 50)
pos2 = lambda q, th: th * (co2["thz_L10"] * q / 10 + co2["thz_L10sq"] * (q / 10) ** 2)  # noqa: E731
x.plot(Lq, [pos2(q, -9.6) - pos2(q, 9.6) for q in Lq], "r--", lw=1,
       label="regression theta_z * (L, L^2): -9.6 vs +9.6 deg")
x.plot(Lq, [0.5 * (pos2(q, -9.6) - pos2(q, 9.6)) for q in Lq], "r:", lw=1,
       label="same, mean over mirror pairs (|theta| 5.3 deg)")
x.axhline(0, color="k", lw=0.5)
x.set_xlabel("L [mm]")
x.set_ylabel("Delta(-ln T) at equal L")
x.set_ylim(-0.25, 0.15)
x.legend(fontsize=6.5)
x.set_title("same L, mirrored grid positions", fontsize=9)
x = ax[1, 1]
rv = np.zeros((21, 21))
wv = np.zeros((21, 21))
rr6 = np.where(n6 > 30, r, 0.0)
for vi in range(4):
    rv += (rr6[vi] * np.minimum(n6[vi], 3000)).sum((2, 3, 4))
    wv += np.where(n6[vi] > 30, np.minimum(n6[vi], 3000), 0).sum((2, 3, 4))
im = x.imshow((rv / np.maximum(wv, 1)).T, origin="lower", cmap="RdBu_r", vmin=-0.08, vmax=0.08,
              extent=[thz.min() - 0.5, thz.max() + 0.5, thy.min() - 0.5, thy.max() + 0.5])
plt.colorbar(im, ax=x, label="mean of -ln T minus pooled curve")
x.set_xlabel("theta_z [deg]")
x.set_ylabel("theta_y [deg]")
x.set_title("per-view residual at equal L (4 volumes, before geometry terms)", fontsize=9)
x = ax[1, 2]
x.plot(Ls[o], lnRH[o], "k.-", ms=3, label="ln(ToT/hit proj / ToT/hit flat), side exit")
x.plot(end["L"][mE], np.log(end["RH"][mE]), "g.", label="end-face exit L > 29")
x.axhline(dlnH_grid, color="r", ls="--", label=f"flat grid row iz0 vs iz20: {dlnH_grid:.3f}")
x.set_xlabel("L [mm]")
x.set_ylabel("ln ToT/hit ratio")
x.set_xlim(0, 32)
x.legend(fontsize=7)
x.set_title("energy proxy: hardening by glass vs across the flat grid", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig2_TL_position_tests.png"), dpi=110)
print("saved")
