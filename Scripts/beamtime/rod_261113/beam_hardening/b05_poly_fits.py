"""Fit polychromatic models (Si 300 um vs CdTe 1 mm, Al filter, anode self-filtration, composite density scale,
12 keV threshold with charge sharing) to the pooled run-3 T(L); predict the position (heel) effect; scatter
estimate; centre-flat ToT/hit stability.
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
import xraylib as xl
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bh_spec as M  # noqa: E402

ROOT = os.environ.get("ROD261113_ROOT", os.getcwd())
OUT = os.path.join(ROOT, "beam_hardening")
RED = os.path.join(OUT, "red")
FIG = os.path.join(OUT, "figs")
D = dict(np.load(os.path.join(RED, "pooled.npz")))
FS = json.load(open(os.path.join(OUT, "flats_summary.json"), encoding="utf-8"))
DT = json.load(open(os.path.join(OUT, "data_tests.json"), encoding="utf-8"))
res = {}

# ---- centre-flat ToT/hit over time (is ToT/hit stable in time at a fixed position?) --------------------
cf = np.load(os.path.join(ROOT, "npy", "cflats.npy")).astype(float)
cft = np.load(os.path.join(OUT, "npy_tmp", "cflats_itot.npy")).astype(float)
names = json.load(open(os.path.join(ROOT, "npy", "cflat_names.json"), encoding="utf-8"))
bad = np.load(os.path.join(ROOT, "npy", "badpix.npy"))
g = ~bad
res["cflat_tot_per_hit"] = {nm: float(cft[i][g].sum() / cf[i][g].sum()) for i, nm in enumerate(names)}
res["cflat_counts"] = {nm: float(cf[i][g].mean()) for i, nm in enumerate(names)}
print(res["cflat_tot_per_hit"])

# ---- data -------------------------------------------------------------------------------------------
ok = D["Ns"] > 2000
Ld, ad = D["Ls"][ok], D["as_"][ok]
okE = (D["Ne"] > 2000) & (D["Le"] > 29.0)
LdE, adE, NE = D["Le"][okE], D["ae"][okE], D["Ne"][okE]
res["data_range_side_L"] = [float(Ld.min()), float(Ld.max())]
res["end_exit_bins_used"] = {"L": LdE.tolist(), "a": adE.tolist(), "n": NE.tolist()}
# fit data: side-exit bins (weight 1 each) + end-face-exit bins at L ~ 30 (weight 3 each, the long-L anchor;
# the unmeasured bar length matters little there: slope ~0.01 to 0.03 /mm)
Lcomb = np.concatenate([Ld, LdE])
acomb = np.concatenate([ad, adE])
wcomb = np.sqrt(np.concatenate([np.ones_like(Ld), 3 * np.ones_like(LdE)]))


EHIT = {}


def build(sensor_kind, sigma=8.0, fK=0.06, p_fl=0.5):
    h, e = M.sensor_hits(sensor_kind, sigma_um=sigma, p_fl=p_fl)
    EHIT[(sensor_kind, sigma)] = e
    return h


def weights(det, tAl, tW, fK=0.06):
    return M.source(tW, fK) * M.filters(tAl) * det


def model_a(p, det, L, fK=0.06, s_fixed=None):
    tAl, tW = p[0], p[1]
    s = p[2] if s_fixed is None else s_fixed
    c0 = p[-1]
    w = weights(det, tAl, tW, fK)
    return c0 - np.log(M.T_of_L(w, L, s))


def fit(det, s_free=True, fK=0.06, Lfit=Lcomb, afit=acomb, wfit=wcomb):
    best = None
    lb = [0.0, 0.0, 0.5, -0.05] if s_free else [0.0, 0.0, -0.05]
    ub = [6.0, 30.0, 1.5, 0.05] if s_free else [6.0, 30.0, 0.05]
    for tAl0, tW0 in itertools.product((0.2, 1.0, 3.0), (1.0, 8.0)):
        p0 = [tAl0, tW0, 1.0, 0.0] if s_free else [tAl0, tW0, 0.0]
        sol = least_squares(lambda p: (model_a(p, det, Lfit, fK, None if s_free else 1.0) - afit) * wfit, p0,
                            bounds=(lb, ub))
        if best is None or sol.cost < best.cost:
            best = sol
    p = best.x
    r = model_a(p, det, Ld, fK, None if s_free else 1.0) - ad
    return p, float(np.sqrt(np.mean(r ** 2))), float(np.max(np.abs(r)))


dets = {}
for kind in ("Si", "CdTe"):
    for sig in (0.0, 8.0, 15.0):
        dets[(kind, sig)] = build(kind, sig)
    print("sensor", kind, "built", flush=True)

fits = {}
LL = np.linspace(0, 32, 129)
curves = {}
for (kind, sig), det in dets.items():
    for s_free in (False, True):
        for fK in ((0.0, 0.06, 0.12) if sig == 8.0 else (0.06,)):
            p, rms, mx = fit(det, s_free, fK)
            key = f"{kind}_sig{sig:g}_fK{fK:g}_{'sfree' if s_free else 's1'}"
            s = p[2] if s_free else 1.0
            w = weights(det, p[0], p[1], fK)
            aL = model_a(p, det, LL, fK, None if s_free else 1.0)
            aE = model_a(p, det, LdE, fK, None if s_free else 1.0)
            fits[key] = {"tAl_mm": float(p[0]), "tW_um": float(p[1]), "s_density": float(s), "c0": float(p[-1]),
                         "rms_side": rms, "maxabs_side": mx,
                         "endexit_mean_resid": float(np.average(aE - adE, weights=NE)) if len(adE) else None,
                         "g6": float(np.interp(6, LL, aL)), "g30": float(np.interp(30, LL, aL)),
                         "T30": float(np.exp(-np.interp(30, LL, aL))),
                         "mean_detected_E_flat_keV": M.mean_edep(w),
                         "mean_detected_E_after_30mm_keV": M.mean_edep(w * np.exp(-s * M.MU_C * 30))}
            curves[key] = aL
            print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in fits[key].items()}), flush=True)

# nominal (bh_model-like) predictions with the threshold: no free parameters except Al
nominal = {}
for kind in ("Si", "CdTe"):
    for tAl in (0.0, 0.5, 1.0, 2.0):
        w = weights(dets[(kind, 8.0)], tAl, 0.0, 0.06)
        T = M.T_of_L(w, np.array([4.0, 6.0, 30.0]))
        nominal[f"{kind}_Al{tAl:g}"] = {"T4": float(T[0]), "T6": float(T[1]), "T30": float(T[2]),
                                        "mean_E_flat": M.mean_edep(w)}
res["nominal_s1_tW0"] = nominal
res["fits"] = fits
# side-only fits (2..16 mm), then predict the 30 mm end-exit value
so = {}
aE30 = float(np.average(adE, weights=NE)) if len(adE) else None
LE30 = float(np.average(LdE, weights=NE)) if len(adE) else None
for kind in ("Si", "CdTe"):
    for s_free in (False, True):
        det = dets[(kind, 8.0)]
        p, rms, mx = fit(det, s_free, 0.06, Ld, ad, np.ones_like(Ld))
        pred = float(model_a(p, det, np.array([LE30]), 0.06, None if s_free else 1.0)[0])
        so[f"{kind}_{'sfree' if s_free else 's1'}"] = {"tAl_mm": float(p[0]), "tW_um": float(p[1]),
                                                        "s": float(p[2]) if s_free else 1.0, "rms_side": rms,
                                                        "pred_a_at_LE30": pred, "meas_a_LE30": aE30, "LE30": LE30}
res["side_only_fits_predict_30mm"] = so
print(json.dumps(so, indent=1), flush=True)

# ---- heel (anode self-filtration gradient) prediction ------------------------------------------------
gz = FS["emission_fit_lnE_per_deg"]["z"]  # d ln(flux)/d theta_z, geometry removed
heel = {}
for key in ("Si_sig8_fK0.06_sfree", "CdTe_sig8_fK0.06_sfree", "CdTe_sig8_fK0.06_s1", "Si_sig8_fK0.06_s1"):
    kind = key.split("_")[0]
    f = fits[key]
    det = dets[(kind, 8.0)]
    w0 = weights(det, f["tAl_mm"], f["tW_um"], 0.06)
    muW = float((w0 * M.MU_W).sum() / w0.sum())  # 1/mm
    dtW_um_per_deg = gz / muW * 1e3  # extra W (um) per degree towards -z (flux lower), heel interpretation
    out = {"mean_muW_per_mm": muW, "dtW_um_per_deg_towards_minus_z": dtW_um_per_deg}
    for th in (9.6,):
        # +9.6 side keeps the fitted tW; the -9.6 side gets 2 * 9.6 deg worth of extra W
        wl = weights(det, f["tAl_mm"], f["tW_um"] + dtW_um_per_deg * 2 * th, 0.06)  # theta_z = -9.6 side
        wh = weights(det, f["tAl_mm"], f["tW_um"], 0.06)  # +9.6 side
        Ls_ = np.array([3.0, 6.0, 10.0, 20.0, 30.0])
        al = -np.log(M.T_of_L(wl, Ls_, f["s_density"]))
        ah = -np.log(M.T_of_L(wh, Ls_, f["s_density"]))
        out["flux_ratio_minus_over_plus"] = float(wl.sum() / wh.sum())
        out["meanE_minus_plus_keV"] = [M.mean_edep(wl), M.mean_edep(wh)]
        out["delta_a_minus_minus_plus_at_L"] = dict(zip(map(str, Ls_), map(float, al - ah)))
        # glass equivalent: L of composite that shifts the mean detected E by the same amount as the heel
        ec = [M.mean_edep(wh * np.exp(-f["s_density"] * M.MU_C * x)) for x in np.linspace(0, 10, 201)]
        out["glass_equiv_mm_meanE"] = float(np.interp(M.mean_edep(wl), ec, np.linspace(0, 10, 201)))
        ek = EHIT[(kind, 8.0)]
        inc_l = M.source(f["tW_um"] + dtW_um_per_deg * 2 * th, 0.06) * M.filters(f["tAl_mm"])
        inc_h = M.source(f["tW_um"], 0.06) * M.filters(f["tAl_mm"])
        out["dln_Ehit_minus_vs_plus"] = float(np.log((inc_l * ek).sum() / (inc_l * det).sum()) -
                                              np.log((inc_h * ek).sum() / (inc_h * det).sum()))
    heel[key] = out
res["heel_prediction"] = heel

# detector obliquity: sensor path 1/cos(theta) at the corner (13.4 deg)
obl = {}
for kind in ("Si", "CdTe"):
    key = f"{kind}_sig8_fK0.06_sfree"
    f = fits[key]
    d0 = M.sensor_hits(kind, sigma_um=8.0)[0]
    d1 = M.sensor_hits(kind, sigma_um=8.0, cos_inc=np.cos(np.radians(13.4)))[0]
    w0 = weights(d0, f["tAl_mm"], f["tW_um"])
    w1 = weights(d1, f["tAl_mm"], f["tW_um"])
    Ls_ = np.array([6.0, 30.0])
    obl[kind] = {"count_ratio_corner": float(w1.sum() / w0.sum()),
                 "delta_a_corner_minus_centre_at_6_30": (-np.log(M.T_of_L(w1, Ls_, f["s_density"])) +
                                                         np.log(M.T_of_L(w0, Ls_, f["s_density"]))).tolist()}
res["detector_obliquity"] = obl

# ---- scatter estimate (single scatter into one pixel, central view, 30 mm bar) --------------------------
# SPR ~ sum over bar depth Z of A_bar (SDD/(SOD+Z))^2 dmu/dOmega(theta~0.3 deg) dZ / (SDD-SOD-Z)^2,
# small-angle scatter is attenuated like the primary along the bar, so it cancels in the ratio.
key = "CdTe_sig8_fK0.06_sfree"
f = fits[key]
w = weights(dets[("CdTe", 8.0)], f["tAl_mm"], f["tW_um"])
w30 = w * np.exp(-f["s_density"] * M.MU_C * 30)
vf, rho_c = 0.52, 0.52 * 2.58 + 0.48 * 1.2
wg = vf * 2.58 / rho_c
th = np.radians(0.3)
dcs = []
for e in M.E:
    rg = sum(wf * (xl.DCS_Rayl_CP(fm, float(e), th) + xl.DCS_Compt_CP(fm, float(e), th)) for fm, wf in M.EGLASS)
    rr = xl.DCS_Rayl_CP(M.EPOXY, float(e), th) + xl.DCS_Compt_CP(M.EPOXY, float(e), th)
    dcs.append((rg * wg + rr * (1 - wg)) * rho_c / 10.0)  # 1/(mm sr)
dcs = np.array(dcs)
dmu = float((w30 * dcs).sum() / w30.sum())
SOD = 1124.46 / 9.5
Z = np.linspace(-16.63, 13.37, 301)
A_bar = 1.364
spr = float(np.trapz(A_bar * (1124.46 / (SOD + Z)) ** 2 * dmu / (1124.46 - SOD - Z) ** 2, Z))
res["scatter_estimate"] = {"dmu_dOmega_per_mm_sr_at_0p3deg": dmu, "SPR_central_pixel_30mm": spr,
                           "note": "independent-atom form factors (upper side for amorphous glass at small q)"}

# ---- mean deposited energy per hit vs L (compare with the measured ToT/hit ratio) ------------------------
ehit = {}
Lg = np.array([0.0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30])
for key in ("Si_sig8_fK0.06_sfree", "CdTe_sig8_fK0.06_sfree", "Si_sig8_fK0.06_s1", "CdTe_sig8_fK0.06_s1",
            "Si_sig0_fK0.06_sfree", "CdTe_sig0_fK0.06_sfree", "Si_sig15_fK0.06_sfree", "CdTe_sig15_fK0.06_sfree"):
    kind, sig = key.split("_")[0], float(key.split("_")[1][3:])
    f = fits[key]
    inc = M.source(f["tW_um"], 0.06) * M.filters(f["tAl_mm"])
    hh, ee = dets[(kind, sig)], EHIT[(kind, sig)]
    vals = []
    for x in Lg:
        att = np.exp(-f["s_density"] * M.MU_C * x)
        vals.append((inc * att * ee).sum() / (inc * att * hh).sum())
    vals = np.array(vals)
    ehit[key] = {"Ehit_keV_at_L": dict(zip(map(str, Lg), map(float, vals))),
                 "ln_ratio_at_L": dict(zip(map(str, Lg), map(float, np.log(vals / vals[0])))),
                 "mean_photon_E_at_L": dict(zip(map(str, Lg), [M.mean_edep(inc * hh * np.exp(-f["s_density"] * M.MU_C * x)) for x in Lg]))}
res["Ehit_vs_L"] = ehit

json.dump(res, open(os.path.join(OUT, "poly_fits.json"), "w", encoding="utf-8"), indent=1)

# ---- figures ---------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 4, figsize=(21, 5.2))
x = ax[0]
x.plot(Ld, ad, "k.", ms=4, label="data: side-wall-exit rays (pooled, 0.25 mm bins)")
x.plot(LdE, adE, "s", color="0.5", ms=4, label="data: end-face exit (L assumes 30 mm bar)")
mu0 = DT["single_mu_through_origin"]["mu_per_mm"]
x.plot(LL, mu0 * LL, "k--", lw=1, label=f"single mu {mu0:.3f}/mm")
cols = {"Si": "tab:blue", "CdTe": "tab:red"}
for kind in ("Si", "CdTe"):
    for sf, ls in (("s1", ":"), ("sfree", "-")):
        k = f"{kind}_sig8_fK0.06_{sf}"
        f = fits[k]
        x.plot(LL, curves[k], ls, color=cols[kind], lw=1.4,
               label=f"{kind}: Al {f['tAl_mm']:.2f} mm, W {f['tW_um']:.1f} um, s {f['s_density']:.2f}, rms {f['rms_side']:.3f}")
for kind in ("Si", "CdTe"):
    w = weights(dets[(kind, 8.0)], 1.0, 0.0)
    x.plot(LL, -np.log(M.T_of_L(w, LL)), "-.", color=cols[kind], lw=0.8, alpha=0.6, label=f"{kind} nominal (Al 1 mm, s 1)")
x.set_ylim(0, 6)
x.set_xlabel("glass-fibre/epoxy path L [mm]")
x.set_ylabel("-ln T")
x.legend(fontsize=6.5, loc="upper left")
x.set_title("run 3: measured -ln T(L) vs single-mu and polychromatic models", fontsize=9)
x = ax[1]
for kind in ("Si", "CdTe"):
    for sf, ls in (("s1", ":"), ("sfree", "-")):
        k = f"{kind}_sig8_fK0.06_{sf}"
        x.plot(Ld, np.interp(Ld, LL, curves[k]) - ad, ls, color=cols[kind], label=k)
x.axhline(0, color="k", lw=0.5)
x.set_ylim(-0.4, 0.4)
x.set_xlabel("L [mm]")
x.set_ylabel("model minus data")
x.legend(fontsize=7)
x.set_title("residuals", fontsize=9)
x = ax[2]
for kind in ("Si", "CdTe"):
    k = f"{kind}_sig8_fK0.06_sfree"
    f = fits[k]
    w = weights(dets[(kind, 8.0)], f["tAl_mm"], f["tW_um"])
    x.plot(M.E, w / w.sum() / 0.5, "-", color=cols[kind], label=f"{kind} best fit, open beam")
    w30 = w * np.exp(-f["s_density"] * M.MU_C * 30)
    x.plot(M.E, w30 / w30.sum() / 0.5, "--", color=cols[kind], label=f"{kind} after 30 mm")
x.set_xlabel("E [keV]")
x.set_ylabel("detected counts per keV (normalised)")
x.legend(fontsize=7)
x.set_title("detected spectra (12 keV threshold)", fontsize=9)
x = ax[3]
okr = (D["Ns"] > 2000) & np.isfinite(D["RHs"])
x.plot(D["Ls"][okr], np.log(D["RHs"][okr]), "k.", ms=4, label="measured ln(ToT/hit proj / flat)")
for key, ls in (("Si_sig8_fK0.06_sfree", "-"), ("CdTe_sig8_fK0.06_sfree", "-"), ("Si_sig0_fK0.06_sfree", ":"),
                ("CdTe_sig0_fK0.06_sfree", ":"), ("Si_sig15_fK0.06_sfree", "--"), ("CdTe_sig15_fK0.06_sfree", "--")):
    kind = key.split("_")[0]
    d = ehit[key]["ln_ratio_at_L"]
    x.plot(Lg, [d[str(v)] for v in Lg], ls, color=cols[kind], label=f"model ln(E/hit) {key.split('_fK')[0]}")
x.set_xlabel("L [mm]")
x.set_ylabel("ln ratio (ToT assumed proportional to E)")
x.legend(fontsize=6.5)
x.set_title("energy per hit vs path: data (ToT) vs model (keV)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_poly_fits.png"), dpi=110)
print(json.dumps({k: v for k, v in res.items() if k != "fits"}, indent=1))
