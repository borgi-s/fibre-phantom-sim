"""Geometry fit, extrapolation, straightness, table and figure for the 260507 pin calibration.
Adopted sign: detector +row = +y (+yd direction); established by the 250905 dM/dxs sign,
the pin-shape scaling test and the 260703 M=8.556 match (see report)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT, PIX

T = {t["idx"]: t for t in json.load(open(os.path.join(OUT, "tips.json"), encoding="utf-8")) if t["found"]}
pairs = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17)]
SIG_V = 0.10
S = +1


def pair_M(s):
    xs, M, eM, dys = [], [], [], []
    for a, b in pairs:
        A, B = T[a], T[b]
        d = B["ys"] - A["ys"]
        xs.append(A["xs"]); dys.append(d)
        M.append((B["yd"] - A["yd"] + s * (B["v_tip"] - A["v_tip"]) * PIX) / d)
        eM.append(np.sqrt(A["ev_tip"] ** 2 + B["ev_tip"] ** 2 + 2 * SIG_V ** 2) * PIX / d)
    return map(np.array, (xs, M, eM, dys))


xs, M, eM, dys = pair_M(S)


def fit(model, p0, x=xs, m=M, e=eM):
    r = least_squares(lambda p: (model(x, p) - m) / e, p0)
    chi2 = np.sum(r.fun ** 2); dof = len(x) - len(p0)
    cov = np.linalg.inv(r.jac.T @ r.jac) * max(1.0, chi2 / dof)
    return r.x, cov, chi2, dof


pin = lambda x, p: p[0] / (x - p[1])
p, cov, chi2, dof = fit(pin, [1124, -1.4])
SDD, X0 = p
eS, eX = np.sqrt(np.diag(cov))
print(f"ADOPTED  SDD={SDD:.3f}+-{eS:.3f}  x_src={X0:.3f}+-{eX:.3f}  rho={cov[0,1]/eS/eX:.3f}  chi2/dof={chi2:.1f}/{dof} (errors scaled by sqrt(chi2/dof)={np.sqrt(chi2/dof):.1f})")
rel = (M - pin(xs, p)) / M
print("relative residuals (1e-4):", np.round(rel * 1e4, 2))
print("equivalent xs error (mm) if all residual were xs:", np.round(-rel * (xs - X0), 3))


def xs_for(Mt, p, cov):
    x = p[1] + p[0] / Mt
    g = np.array([1 / Mt, 1.0])
    return x, np.sqrt(g @ cov @ g)


# --- alternative models for the systematic spread of the extrapolation
models = {}
models["pinhole (adopted)"] = (pin, [1124, -1.4])
models["pinhole + ys scale nonlin (1/M quad)"] = (lambda x, q: 1.0 / ((x - q[1]) / q[0] + q[2] * (x - 500) ** 2), [1124, -1.4, 0.0])
print("\nM=22/22.5/23 under alternative models:")
alt = {}
for name, (mod, p0) in models.items():
    q, C, c2, dfree = fit(mod, p0)
    out = []
    for Mt in (22, 22.5, 23):
        # numeric solve of mod(x)=Mt using the fitted params (no d/dys term at xs~50: pure geometry)
        if "yd offset" in name:
            x = q[1] + q[0] / Mt
        elif "quad" in name:
            from scipy.optimize import brentq
            x = brentq(lambda xx: mod(xx, q) - Mt, 20, 120)
        else:
            x = q[1] + q[0] / Mt
        out.append(x)
    alt[name] = out
    print(f"  {name:40s} params={np.round(q, 6)} chi2/dof={c2:.1f}/{dfree}  xs(22,22.5,23)={np.round(out, 3)}  M(130)={mod(np.array([130.0]), q)[0] if 'yd' not in name else q[0]/(130-q[1]):.4f}")

# subsets / jackknife
print("\nleave-one-out and near-source subsets:")
loo = []
for k in range(len(xs)):
    m_ = np.ones(len(xs), bool); m_[k] = False
    q, C, _, _ = fit(pin, [1124, -1.4], xs[m_], M[m_], eM[m_])
    loo.append(q[1] + q[0] / 22)
    print(f"  drop xs={xs[k]:.0f}: SDD={q[0]:.3f} x_src={q[1]:.3f} xs(22)={loo[-1]:.3f}")
loo = np.array(loo)
sig_jack = np.sqrt((len(loo) - 1) / len(loo) * np.sum((loo - loo.mean()) ** 2))
print(f"  jackknife sigma xs(22) = {sig_jack:.3f}")
for n in (3, 4, 5):
    q, C, c2, dfree = fit(pin, [1124, -1.4], xs[:n], M[:n], eM[:n])
    xx, ee = xs_for(22, q, C)
    print(f"  first {n} pairs (xs<={xs[n-1]:.0f}): SDD={q[0]:.3f} x_src={q[1]:.3f}  xs(22)={xx:.3f}+-{ee:.3f}")

# unweighted relative fit
r = least_squares(lambda q: (pin(xs, q) - M) / M, [1124, -1.4])
print(f"  equal relative weights: SDD={r.x[0]:.3f} x_src={r.x[1]:.3f} xs(22)={r.x[1]+r.x[0]/22:.3f}")

# --- predictions
print("\nPREDICTIONS (adopted fit):")
pred = {}
for Mt in (22, 22.5, 23):
    x, e = xs_for(Mt, p, cov)
    spread = max(abs(v[[22, 22.5, 23].index(Mt)] - x) for v in alt.values())
    qn, Cn, _, _ = fit(pin, [1124, -1.4], xs[:4], M[:4], eM[:4])
    spread = max(spread, abs(qn[1] + qn[0] / Mt - x))
    tot = np.sqrt(e ** 2 + spread ** 2 + sig_jack ** 2)
    pred[Mt] = (x, e, spread, tot)
    print(f"  M={Mt}: xs={x:.3f}  stat+-{e:.3f}  model-spread {spread:.3f}  jackknife {sig_jack:.3f}  -> total +-{tot:.3f} mm;  SOD={x-X0:.3f} mm")
    print(f"        dM/dxs at that point = {-Mt**2/SDD:.4f} per mm;  M range for +-1 total sigma: {SDD/(x+tot-X0):.3f} .. {SDD/(x-tot-X0):.3f}")

# M uncertainty vs xs (statistical, from covariance)
def sigM(x):
    g = np.array([1 / (x - X0), SDD / (x - X0) ** 2])
    return np.sqrt(g @ cov @ g)

print("\nTABLE: xs_motor | SOD=xs-x_src (mm) | M | sigma_M(stat) | sigma_M/M")
tab = []
for x in [128, 228, 328, 428, 528, 628, 728, 828, 928, 46, 48, 50, 52, 54, 130, 131.5]:
    m = SDD / (x - X0)
    meas = ""
    if x in xs:
        meas = f" (measured {M[list(xs).index(x)]:.5f})"
    tab.append((x, x - X0, m, sigM(x)))
    print(f"  {x:7.1f} | {x - X0:8.3f} +- {eX:.3f} | {m:8.4f} | {sigM(x):.4f} | {sigM(x)/m*1e4:.1f}e-4{meas}")

# --- absolute-position model over all 17 frames (independent of pairing)
fr = sorted(T)
X = np.array([T[i]["xs"] for i in fr]); YS = np.array([T[i]["ys"] for i in fr]); YD = np.array([T[i]["yd"] for i in fr])
V = np.array([T[i]["v_tip"] for i in fr]); U = np.array([T[i]["u_tip"] for i in fr])
for s in (+1, -1):
    def res_abs(q):
        Mi = q[0] / (X - q[1])
        pred_ = q[2] + Mi * (YS + q[3]) - YD   # lab y of tip on detector (mm), relative to detector ref
        return (s * V * PIX - pred_) / (SIG_V * PIX)
    ra = least_squares(res_abs, [1124 if s > 0 else 1172, 0, 0, 0])
    c2 = np.sum(ra.fun ** 2); Ca = np.linalg.inv(ra.jac.T @ ra.jac) * max(1, c2 / (len(X) - 4))
    print(f"\nABSOLUTE model s={s:+d}: SDD={ra.x[0]:.3f}+-{np.sqrt(Ca[0,0]):.3f} x_src={ra.x[1]:.3f}+-{np.sqrt(Ca[1,1]):.3f} "
          f"chi2/dof={c2:.0f}/{len(X)-4}  rms resid={np.std(ra.fun)*SIG_V:.3f} px")
    if s == S:
        abs_fit = ra.x

# --- straightness of the xs track (frames with fixed yd=-150, plus all frames)
Mi = SDD / (X - X0)
# y: image lab position minus commanded part; model A + Mi*e0 (e0 = track offset from source, see report)
Ylab = S * V * PIX + YD - Mi * YS
Ay = np.c_[np.ones_like(Mi), Mi]
cy = np.linalg.lstsq(Ay, Ylab, rcond=None)[0]
ry = Ylab - Ay @ cy
# z: rows/cols rotation from the pair vectors
kap = np.mean([(T[b]["u_tip"] - T[a]["u_tip"]) / (T[b]["v_tip"] - T[a]["v_tip"]) for a, b in pairs])
Zlab = (U - kap * V) * PIX
Az = np.c_[np.ones_like(Mi), Mi]
cz = np.linalg.lstsq(Az, Zlab, rcond=None)[0]
rz = Zlab - Az @ cz
Zraw = U * PIX
czr = np.linalg.lstsq(Az, Zraw, rcond=None)[0]; rzr = Zraw - Az @ czr
print(f"\nimage-plane rotation of the y motion: du/dv = {kap:.4f} ({np.degrees(np.arctan(kap)):.2f} deg); per-pair:",
      np.round([(T[b]["u_tip"] - T[a]["u_tip"]) / (T[b]["v_tip"] - T[a]["v_tip"]) for a, b in pairs], 4))
print(f"y: track offset at source e0_y = {cy[1]*1e3:.1f} um (image moves e0*dM); residual rms {ry.std()*1e3:.1f} um on detector = "
      f"{np.sqrt(np.mean((ry/Mi)**2))*1e3:.1f} um at the pin; max |res/M| {np.max(np.abs(ry/Mi))*1e3:.1f} um")
print(f"z: e0_z = {cz[1]*1e3:.1f} um; residual rms {rz.std()*1e3:.1f} um on det = {np.sqrt(np.mean((rz/Mi)**2))*1e3:.1f} um at pin (no rotation corr: {np.sqrt(np.mean((rzr/Mi)**2))*1e3:.1f} um)")
for i, x, a_, b_, m_ in zip(fr, X, ry / Mi * 1e3, rz / Mi * 1e3, Mi):
    print(f"   frame {i:2d} xs={x:5.0f} M={m_:6.3f}  y_res_at_pin={a_:+7.1f} um  z_res_at_pin={b_:+7.1f} um")
# z tip positions in pixels vs xs for re-centering
print("tip u (px) per frame:", np.round(U, 2))
# the yd=-150 frames only, raw tip v: show how much image moves per xs for fixed ys/yd (not commanded)

json.dump(dict(SDD=SDD, X0=X0, cov=cov.tolist(), pred={str(k): v for k, v in pred.items()}), open(os.path.join(OUT, "final.json"), "w", encoding="utf-8"), indent=1)

# ---------------- figure
xs_m, M_m, eM_m, _ = pair_M(-1)
pold, cold, _, _ = fit(pin, [1172, 1.3], xs_m, M_m, eM_m)
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
a = ax[0, 0]
xx = np.linspace(40, 940, 600)
a.plot(xx, SDD / (xx - X0), "-", color="#1f5fa8", lw=1.6, label=f"adopted fit: SDD={SDD:.2f}, x_src={X0:.2f} mm")
a.plot(xx, 1171.57 / (xx - 0.76), "--", color="#c0392b", lw=1.2, label="previous geometry: SDD=1171.57, x_src=+0.76")
a.errorbar(xs, M, yerr=eM, fmt="o", color="#1f5fa8", ms=5, label="pin pairs (+row = +y)")
a.plot(xs_m, M_m, "x", color="#c0392b", ms=6, label="pin pairs, flipped sign (old convention)")
a.plot([130], [8.556], "*", color="#27ae60", ms=13, label="260703 scan, 110 kV: M=8.556")
for Mt in (22, 22.5, 23):
    a.axhline(Mt, color="0.7", lw=0.6)
a.plot([pred[22][0]], [22], "s", color="k", ms=6, label=f"M=22 at xs={pred[22][0]:.2f}+-{pred[22][3]:.2f}")
a.set_yscale("log"); a.set_xlabel("xs motor (mm)"); a.set_ylabel("M"); a.set_title("Magnification vs xs")
a.legend(fontsize=7.5); a.grid(alpha=0.3)

a = ax[0, 1]
a.errorbar(xs, rel * 1e4, yerr=eM / M * 1e4, fmt="o", color="#1f5fa8")
a.axhline(0, color="k", lw=0.8)
a.set_xlabel("xs motor (mm)"); a.set_ylabel("(M_meas - M_fit)/M  [1e-4]")
ax2 = a.twinx(); ax2.plot(xs, -rel * (xs - X0), "^", color="0.5", ms=4); ax2.set_ylabel("equivalent xs error (mm), grey", color="0.4")
a.set_title(f"Residuals, chi2/dof={chi2:.0f}/{dof} (systematic, ~3e-4)"); a.grid(alpha=0.3)

a = ax[1, 0]
a.plot(xs, 1 / M, "o", color="#1f5fa8", label="1/M measured")
a.plot(xx, (xx - X0) / SDD, "-", color="#1f5fa8", lw=1.2, label="linear 1/M (pinhole)")
a.plot([130, 130.5, 131, 131.5], 1 / np.array([8.6283, 8.6049, 8.5775, 8.5497]), "d", color="#8e44ad", ms=5, label="250905 scan (2025), registration")
a.plot([130], [1 / 8.556], "*", color="#27ae60", ms=12, label="260703, M=8.556")
a.axhline(1 / 22, color="k", lw=0.6, ls=":"); a.text(150, 1 / 22 + 0.008, "M = 22", fontsize=8)
a.set_xlabel("xs motor (mm)"); a.set_ylabel("1/M"); a.set_title("1/M vs xs: intercept gives the source position")
a.set_xlim(-10, 950); a.set_ylim(0, 0.87); a.legend(fontsize=8); a.grid(alpha=0.3)
ins = a.inset_axes([0.58, 0.08, 0.38, 0.38])
xz = np.linspace(-3, 140, 200)
ins.plot(xz, (xz - X0) / SDD, "-", color="#1f5fa8"); ins.plot(xz, (xz - 0.76) / 1171.57, "--", color="#c0392b")
ins.plot(xs[:1], 1 / M[:1], "o", color="#1f5fa8"); ins.plot([130], [1 / 8.556], "*", color="#27ae60", ms=10)
ins.axhline(1 / 22, color="k", lw=0.6, ls=":"); ins.set_xlim(-3, 140); ins.set_ylim(-0.003, 0.125); ins.tick_params(labelsize=7); ins.grid(alpha=0.3)

a = ax[1, 1]
xe = np.linspace(40, 140, 200)
sm = np.array([sigM(v) for v in xe])
a.plot(xe, sm / (SDD / (xe - X0)) * 1e4, color="#1f5fa8", label="stat. sigma_M/M (fit cov, scaled)")
a.set_xlabel("xs motor (mm)"); a.set_ylabel("sigma_M / M  [1e-4]")
a.axvline(pred[22][0], color="k", ls=":", lw=0.8); a.axvline(128, color="0.5", ls="--", lw=0.8)
a.text(129, a.get_ylim()[1] * 0.9 if a.get_ylim()[1] > 0 else 1, "nearest calib. point", fontsize=7, color="0.4")
a.set_title(f"Extrapolation: xs(22)={pred[22][0]:.2f}, xs(22.5)={pred[22.5][0]:.2f}, xs(23)={pred[23][0]:.2f} mm")
a.text(0.35, 0.6, f"x_src = {X0:.2f} +- {eX:.2f} mm (stat)\nxs(M=22): stat +-{pred[22][1]:.2f}, total +-{pred[22][3]:.2f} mm\n(total adds 1/M curvature model and jackknife)\nM(xs) at xs~50: total +-{0.4304*pred[22][3]:.2f}", transform=a.transAxes, fontsize=8)
a.grid(alpha=0.3); a.legend(fontsize=8)
plt.tight_layout()
fp = os.path.join(OUT, "pincal_M_vs_xs.png")
plt.savefig(fp, dpi=110)
print("figure:", fp, os.path.getsize(fp) / 1e6, "MB")
