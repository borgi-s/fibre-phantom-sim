import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
from common import OUT, PIX

T = [t for t in json.load(open(os.path.join(OUT, "tips.json"), encoding="utf-8")) if t["found"]]
by = {t["idx"]: t for t in T}
pairs = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17)]
SIG_V = 0.10  # px, adopted per-frame v uncertainty (see report: max of formal and pair-scatter based)

out = {}
for s in (+1, -1):
    print(f"\n===== sign hypothesis s={s:+d}: +row = {'+y (yd direction)' if s > 0 else '-y'} =====")
    xs, M, eM, dvs = [], [], [], []
    for a, b in pairs:
        A, B = by[a], by[b]
        dv = B["v_tip"] - A["v_tip"]
        du = B["u_tip"] - A["u_tip"]
        dvec = np.hypot(dv, du) * np.sign(dv)
        dys = B["ys"] - A["ys"]
        dyd = B["yd"] - A["yd"]
        m = (dyd + s * dv * PIX) / dys
        mvec = (dyd + s * dvec * PIX) / dys
        em = np.sqrt(A["ev_tip"] ** 2 + B["ev_tip"] ** 2 + 2 * SIG_V ** 2) * PIX / dys
        xs.append(A["xs"]); M.append(m); eM.append(em); dvs.append(dv)
        print(f"xs={A['xs']:5.0f} dys={dys:8.4f} dyd={dyd:5.0f} dv={dv:9.3f}px du={du:6.3f}px  M={m:.5f} (vector {mvec:.5f}) +-{em:.5f}  M_assumed={dyd/dys:.5f}")
    xs, M, eM = map(np.array, (xs, M, eM))

    def resid(p):
        return (p[0] / (xs - p[1]) - M) / eM

    r = least_squares(resid, [1148, 0])
    J = r.jac
    cov = np.linalg.inv(J.T @ J)
    chi2 = np.sum(r.fun ** 2); dof = len(xs) - 2
    cov_s = cov * max(1, chi2 / dof)
    SDD, x0 = r.x
    eS, ex = np.sqrt(np.diag(cov_s))
    rho = cov_s[0, 1] / (eS * ex)
    print(f"free fit: SDD={SDD:.3f}+-{eS:.3f}  x_src={x0:.3f}+-{ex:.3f}  corr={rho:.3f}  chi2/dof={chi2:.2f}/{dof}")
    print("   residuals M_meas-M_fit:", np.round(M - SDD / (xs - x0), 5), " in sigma:", np.round(r.fun, 2))
    # fixed SDD
    r2 = least_squares(lambda p: (1171.57 / (xs - p[0]) - M) / eM, [0])
    chi2b = np.sum(r2.fun ** 2)
    e2 = np.sqrt(np.linalg.inv(r2.jac.T @ r2.jac)[0, 0] * max(1, chi2b / (len(xs) - 1)))
    print(f"SDD fixed 1171.57: x_src={r2.x[0]:.3f}+-{e2:.3f} chi2/dof={chi2b:.1f}/{len(xs)-1}")
    # 1/M linearity: fit 1/M = a + b xs (+ c xs^2)
    w = M ** 2 / eM  # 1/sigma of 1/M
    for deg in (1, 2):
        p, V = np.polyfit(xs, 1 / M, deg, w=w, cov="unscaled")
        res = (1 / M - np.polyval(p, xs)) * w
        print(f"1/M poly deg{deg}: coef={p}, +-{np.sqrt(np.diag(V))}, chi2={np.sum(res**2):.2f}")
    # alternative tip point: centreline 30 px behind the tip
    Mb = np.array([(by[b]["yd"] - by[a]["yd"] + s * (by[b]["v_back30"] - by[a]["v_back30"]) * PIX) / (by[b]["ys"] - by[a]["ys"]) for a, b in pairs])
    MB = np.array([(by[b]["yd"] - by[a]["yd"] + s * (by[b]["v_B"] - by[a]["v_B"]) * PIX) / (by[b]["ys"] - by[a]["ys"]) for a, b in pairs])
    print("M using v 30px behind tip:", np.round(Mb, 5))
    print("M using centroid method B:", np.round(MB, 5))
    print("diff A-B centroid (x1e4):", np.round((M - MB) * 1e4, 2))
    out[s] = dict(xs=xs.tolist(), M=M.tolist(), eM=eM.tolist(), SDD=SDD, x0=x0, eS=eS, ex=ex, cov=cov_s.tolist(), chi2=chi2, dof=dof,
                  x0_fixed=r2.x[0], ex_fixed=e2, chi2_fixed=chi2b)

json.dump({str(k): v for k, v in out.items()}, open(os.path.join(OUT, "pairfit.json"), "w", encoding="utf-8"), indent=1)
