"""Neither sensor fits T(L) as a pure narrow-beam polychromatic transmission (b05). Test an additive component:
T_meas = (1 - b) T_model(L) + b T_floor, with T_floor = 1 (open-beam photons reaching the shadow, e.g. off-focal
radiation or detector glare) or a hard channel (only E > Ec detected through an extra path).
Also: free non-negative effective detected spectrum (NNLS over energy bins, with and without a floor),
ToT/hit predictions of the floor model, and a spatial test of the floor (central views: -ln T at L ~ 30 mm vs
distance from the bar shadow edge).
"""
import itertools
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy import ndimage as ndi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bh_spec as M  # noqa: E402
import bh_geom as G  # noqa: E402

ROOT = os.environ.get("ROD261113_ROOT", os.getcwd())
OUT = os.path.join(ROOT, "beam_hardening")
RED = os.path.join(OUT, "red")
FIG = os.path.join(OUT, "figs")
D = dict(np.load(os.path.join(RED, "pooled.npz")))
res = {}
ok = D["Ns"] > 2000
Ld, ad = D["Ls"][ok], D["as_"][ok]
okE = (D["Ne"] > 2000) & (D["Le"] > 29.0)
LdE, adE = D["Le"][okE], D["ae"][okE]
Lc = np.concatenate([Ld, LdE])
ac = np.concatenate([ad, adE])
wc = np.sqrt(np.concatenate([np.ones_like(Ld), 3 * np.ones_like(LdE)]))
okr = ok & np.isfinite(D["RHs"])
LR, lnR = D["Ls"][okr], np.log(D["RHs"][okr])
okrE = okE & np.isfinite(D["RHe"])
LRE, lnRE = D["Le"][okrE], np.log(D["RHe"][okrE])

HE = {k: M.sensor_hits(k, sigma_um=8.0) for k in ("Si", "CdTe")}
HE["Si500"] = M.sensor_hits("Si", sigma_um=8.0, thick_mm=0.5)


def T_floor_model(p, kind, L, mode):
    tAl, tW, s, b = p[:4]
    h = HE[kind][0]
    inc = M.source(tW, 0.06) * M.filters(tAl)
    w = inc * h
    Tm = M.T_of_L(w, L, s)
    if mode == "open":
        Tf = 1.0
    else:  # hard channel: only E > Ec, flat response, same glass path
        Ec = p[4]
        wh = inc * (M.E > Ec)
        Tf = M.T_of_L(wh, L, s)
    return (1 - b) * Tm + b * Tf


def fit_floor(kind, mode, s_free):
    best = None
    ecs = (45.0, 55.0, 65.0, 75.0, 85.0, 95.0) if mode == "hard" else (None,)
    for tAl0, b0, ec in itertools.product((0.3, 1.0, 2.5), (0.03, 0.1), ecs):
        lb = [0.0, 0.0, 0.5 if s_free else 0.999, 0.0] + ([ec - 0.01] if mode == "hard" else [])
        ub = [6.0, 30.0, 1.5 if s_free else 1.001, 0.5] + ([ec + 0.01] if mode == "hard" else [])
        p0 = [tAl0, 1.0, 1.0, b0] + ([ec] if mode == "hard" else [])
        sol = least_squares(lambda p: (-np.log(T_floor_model(p, kind, Lc, mode)) - ac) * wc, p0, bounds=(lb, ub))
        if best is None or sol.cost < best.cost:
            best = sol
    p = best.x
    r = -np.log(T_floor_model(p, kind, Ld, mode)) - ad
    rE = -np.log(T_floor_model(p, kind, LdE, mode)) - adE
    return p, float(np.sqrt(np.mean(r ** 2))), float(np.mean(rE)) if len(rE) else None


fl = {}
LL = np.linspace(0, 32, 129)
curves = {}
for kind in ("Si", "CdTe", "Si500"):
    for mode in ("open", "hard"):
        for s_free in (False, True):
            p, rms, rE = fit_floor(kind, mode, s_free)
            key = f"{kind}_{mode}_{'sfree' if s_free else 's1'}"
            fl[key] = {"tAl_mm": float(p[0]), "tW_um": float(p[1]), "s": float(p[2]), "b": float(p[3]),
                       "Ec_keV": float(p[4]) if mode == "hard" else None, "rms_side": rms, "end30_resid": rE,
                       "T6": float(T_floor_model(p, kind, np.array([6.0]), mode)[0]),
                       "T30": float(T_floor_model(p, kind, np.array([30.0]), mode)[0])}
            curves[key] = (p, -np.log(T_floor_model(p, kind, LL, mode)))
            print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fl[key].items()}, flush=True)
res["floor_fits"] = fl

# ---- kVp sensitivity: best fit per kVp (Al, tW, b free, s = 1) ------------------------------------------
kv = {}
for kind in ("Si", "CdTe"):
    hh = HE[kind][0]
    for kvp in (80.0, 95.0, 110.0, 130.0, 150.0):
        def mod(q, L):
            inc = M.source(q[1], 0.06, kvp) * M.filters(q[0])
            return -np.log((1 - q[2]) * M.T_of_L(inc * hh, L) + q[2])
        best = None
        for tAl0, b0 in itertools.product((0.3, 1.5), (0.0, 0.08)):
            sol = least_squares(lambda q: (mod(q, Lc) - ac) * wc, [tAl0, 1.0, b0], bounds=([0, 0, 0], [6, 30, 0.5]))
            if best is None or sol.cost < best.cost:
                best = sol
        q = best.x
        r = mod(q, Ld) - ad
        kv[f"{kind}_{kvp:g}kV"] = {"tAl_mm": float(q[0]), "tW_um": float(q[1]), "b": float(q[2]),
                                   "rms_side": float(np.sqrt(np.mean(r ** 2))),
                                   "end30_resid": float(np.mean(mod(q, LdE) - adE)) if len(adE) else None}
        print(kind, kvp, kv[f"{kind}_{kvp:g}kV"], flush=True)
res["kvp_scan"] = kv

# ---- heel prediction with the floor models -----------------------------------------------------------
FS = json.load(open(os.path.join(OUT, "flats_summary.json"), encoding="utf-8"))
gz = FS["emission_fit_lnE_per_deg"]["z"]
heel = {}
for key in ("Si_open_s1", "Si500_open_s1", "CdTe_open_s1", "Si_open_sfree"):
    kind = key.split("_")[0]
    p = curves[key][0]
    hh, ee = HE[kind]
    inc0 = M.source(p[1], 0.06) * M.filters(p[0])
    muW = float((inc0 * hh * M.MU_W).sum() / (inc0 * hh).sum())
    dtW = gz / muW * 1e3  # um of W per degree, more towards -z
    incl = M.source(p[1] + dtW * 19.2, 0.06) * M.filters(p[0])  # theta_z = -9.6 side
    Ls_ = np.array([3.0, 6.0, 10.0, 16.0, 30.0])

    def a_of(inc):
        return -np.log((1 - p[3]) * M.T_of_L(inc * hh, Ls_, p[2]) + p[3])

    heel[key] = {"dtW_um_per_deg": dtW, "flux_ratio_minus_over_plus": float((incl * hh).sum() / (inc0 * hh).sum()),
                 "delta_a_minus_minus_plus": dict(zip(map(str, Ls_), map(float, a_of(incl) - a_of(inc0)))),
                 "dln_Ehit_minus_vs_plus_flat": float(np.log((incl * ee).sum() / (incl * hh).sum()) -
                                                      np.log((inc0 * ee).sum() / (inc0 * hh).sum())),
                 "measured_dlnToT_per_hit_flat_iz0_vs_iz20": float(np.log(FS["tot_per_hit"]["row_iz0"] / FS["tot_per_hit"]["row_iz20"]))}
res["heel_with_floor"] = heel
print(json.dumps(heel, indent=1), flush=True)

# profile of the fit quality vs Al for Si + open floor (s = 1): how well is Al constrained?
prof = {}
for tAl in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
    best = None
    for b0 in (0.03, 0.1):
        sol = least_squares(lambda q: (-np.log(T_floor_model([tAl, q[0], 1.0, q[1]], "Si", Lc, "open")) - ac) * wc,
                            [1.0, b0], bounds=([0.0, 0.0], [30.0, 0.5]))
        if best is None or sol.cost < best.cost:
            best = sol
    r = -np.log(T_floor_model([tAl, best.x[0], 1.0, best.x[1]], "Si", Ld, "open")) - ad
    prof[str(tAl)] = {"tW_um": float(best.x[0]), "b": float(best.x[1]), "rms_side": float(np.sqrt(np.mean(r ** 2))),
                      "cost": float(best.cost)}
res["Si_open_floor_profile_vs_Al"] = prof
print(json.dumps(prof, indent=0), flush=True)

# ---- NNLS effective detected spectrum (counts weight per energy bin), with / without an open floor ----------
Eb = np.arange(12.0, 110.0, 4.0)
mu_b = np.interp(Eb + 2.0, M.E, M.MU_C)
Tdat = np.exp(-ac)
A = np.exp(-mu_b[None, :] * Lc[:, None])
nn = {}
for floor in (False, True):
    Am = np.concatenate([A, np.ones((len(Lc), 1))], 1) if floor else A
    # weight relative errors: fit T with weight 1/T (equivalent to fitting -ln T to first order), add sum-to-one row
    Wr = (wc / Tdat)[:, None]
    lam = 50.0
    Aw = np.concatenate([Am * Wr, lam * np.ones((1, Am.shape[1]))])
    yw = np.concatenate([Tdat * Wr[:, 0], [lam]])
    x, rn = nnls(Aw, yw)
    pred = Am @ x
    r = -np.log(pred[: len(Ld)]) + np.log(Tdat[: len(Ld)])
    nn["floor" if floor else "nofloor"] = {"weights": dict(zip([f"{e:g}" for e in Eb], map(float, x[: len(Eb)]))),
                                           "floor_b": float(x[-1]) if floor else 0.0, "sum": float(x.sum()),
                                           "rms_side": float(np.sqrt(np.mean(r ** 2)))}
res["nnls_spectrum"] = nn

# ---- ToT/hit predictions of the floor models -----------------------------------------------------------
tot = {}
for key in ("Si_open_s1", "Si_open_sfree", "CdTe_open_s1"):
    kind = key.split("_")[0]
    p = curves[key][0]
    hh, ee = HE[kind]
    inc = M.source(p[1], 0.06) * M.filters(p[0])
    out = []
    f0h, f0e = (inc * hh).sum(), (inc * ee).sum()  # floor photons carry the open-beam spectrum
    b = p[3]
    for x in LL:
        att = np.exp(-p[2] * M.MU_C * x)
        prim_h, prim_e = (inc * att * hh).sum(), (inc * att * ee).sum()
        tp = (1 - b) * prim_h / f0h
        wp = tp / (tp + b)  # fraction of hits from the primary
        out.append(wp * prim_e / prim_h + (1 - wp) * f0e / f0h)
    out = np.array(out)
    tot[key] = np.log(out / out[0])
    res.setdefault("tot_pred_ln_ratio", {})[key] = {str(x): float(np.interp(x, LL, tot[key])) for x in (2, 6, 10, 16, 30)}
# pure models (no floor) for reference
for kind in ("Si", "CdTe"):
    hh, ee = HE[kind]
    inc = M.source(0.0, 0.06) * M.filters(1.0)
    v = np.array([(inc * np.exp(-M.MU_C * x) * ee).sum() / (inc * np.exp(-M.MU_C * x) * hh).sum() for x in LL])
    tot[f"{kind}_Al1_nofloor"] = np.log(v / v[0])
res["tot_measured"] = {"side": {str(x): float(np.interp(x, LR, lnR)) for x in (2, 6, 10, 16)},
                       "end30": float(np.mean(lnRE)) if len(lnRE) else None}


# ---- spatial test: central views, L ~ 30 mm, -ln T vs distance from the shadow edge -----------------------
mask = np.load(os.path.join(ROOT, "recon", "V0_r8_wall", "mask_pass2.npy"))
nrm, h, verts = G.polygon_from_mask(mask)
bad = np.load(os.path.join(ROOT, "npy", "badpix.npy"))
F = np.load(os.path.join(ROOT, "npy", "flats.npy"))
prof_edge = {}
dist_bins = np.arange(0, 130, 8)
for v in ("V0", "V1", "V2", "V3"):
    P = np.load(os.path.join(ROOT, "npy", v + ".npy"))
    s = G.EXP[v] / 60.0 * G.GFAC[v]
    acc = np.zeros(len(dist_bins) - 1)
    cnt = np.zeros(len(dist_bins) - 1)
    for iz in (9, 10, 11):
        for iy in (9, 10, 11):
            S_, Pp = G.view_geom(iz, iy)
            L, zlo, zhi, ein, eout = G.path_lengths(S_, Pp, nrm, h, G.D_UP[v], 30.0)
            Lpp = G.path_lengths(S_, Pp, nrm, h, G.D_UP[v], 30.0, +0.06)[0]
            dist = ndi.distance_transform_edt(Lpp > 0)  # px from the nearest open-beam pixel
            with np.errstate(divide="ignore"):
                a = -np.log(np.clip(P[iz, iy].astype(float), 0.5, None) / (F[iz, iy].astype(float) * s))
            sel = (~bad) & ein & eout & (np.abs(L - 30.0) < 0.05)
            sel[:3] = sel[-3:] = False
            sel[:, :3] = sel[:, -3:] = False
            bi = np.digitize(dist[sel], dist_bins) - 1
            m = (bi >= 0) & (bi < len(acc))
            acc += np.bincount(bi[m], a[sel][m], len(acc))
            cnt += np.bincount(bi[m], minlength=len(acc))
    prof_edge[v] = (acc / np.maximum(cnt, 1), cnt)
    del P
res["central_views_a_vs_edge_distance_px"] = {v: {f"{dist_bins[i]}-{dist_bins[i + 1]}": [float(m[i]), int(c[i])]
                                                  for i in range(len(m)) if c[i] > 200}
                                              for v, (m, c) in prof_edge.items()}

json.dump(res, open(os.path.join(OUT, "floor_tests.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("floor_fits",)}, indent=1))

# ---- figure ------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 4, figsize=(21, 5.2))
x = ax[0]
x.plot(Ld, ad, "k.", ms=4, label="data, side-wall exit")
x.plot(LdE, adE, "s", color="0.4", ms=5, label="data, end-face exit (~30 mm)")
cl = {"Si": "tab:blue", "CdTe": "tab:red", "Si500": "tab:cyan"}
for key in ("Si_open_s1", "Si500_open_s1", "CdTe_open_s1", "Si_hard_s1"):
    kind = key.split("_")[0]
    f = fl[key]
    lab = f"{key}: Al {f['tAl_mm']:.2f} mm, W {f['tW_um']:.1f} um, b {f['b']:.3f}" + (f", Ec {f['Ec_keV']:.0f}" if f["Ec_keV"] else "") + f", rms {f['rms_side']:.3f}"
    x.plot(LL, curves[key][1], "-" if "open" in key else "--", color=cl[kind], label=lab)
x.set_xlabel("L [mm]")
x.set_ylabel("-ln T")
x.set_ylim(0, 3.5)
x.legend(fontsize=6.5, loc="lower right")
x.set_title("narrow-beam model + additive component b", fontsize=9)
x = ax[1]
for key in ("Si_open_s1", "Si500_open_s1", "CdTe_open_s1", "Si_hard_s1"):
    kind = key.split("_")[0]
    p = curves[key][0]
    x.plot(Ld, np.interp(Ld, LL, curves[key][1]) - ad, ".-" if "open" in key else ".--", color=cl[kind], ms=3, label=key)
x.axhline(0, color="k", lw=0.5)
x.set_ylim(-0.15, 0.15)
x.set_xlabel("L [mm]")
x.set_ylabel("model minus data")
x.legend(fontsize=7)
x.set_title("residuals (side-exit range)", fontsize=9)
x = ax[2]
x.plot(LR, lnR, "k.", ms=4, label="measured ln ToT/hit ratio (side)")
x.plot(LRE, lnRE, "s", color="0.4", ms=5, label="measured (end exit ~30 mm)")
for key, st in (("Si_open_s1", "-"), ("CdTe_open_s1", "-"), ("Si_Al1_nofloor", ":"), ("CdTe_Al1_nofloor", ":")):
    x.plot(LL, tot[key], st, color=cl[key.split("_")[0]], label=f"model E/hit {key}")
x.set_xlabel("L [mm]")
x.set_ylabel("ln ratio (ToT taken proportional to E)")
x.legend(fontsize=7)
x.set_title("energy per hit: data vs models", fontsize=9)
x = ax[3]
for v, (m, c) in prof_edge.items():
    k = c > 200
    x.plot(0.5 * (dist_bins[1:] + dist_bins[:-1])[k], m[k], ".-", label=v)
x.set_xlabel("distance from nearest open-beam pixel [px]")
x.set_ylabel("-ln T at L = 30 mm (central 3x3 views)")
x.legend(fontsize=8)
x.set_title("is the extra signal a halo from the open beam?", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_floor_tests.png"), dpi=110)
print("saved")
