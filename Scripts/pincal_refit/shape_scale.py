"""Sign-free check of the source position: the pin silhouette is the same physical
object in every frame, so its projected width profile scales with M. Matching
the width profile w(t) (t = distance behind the tip, px) of each frame to the
xs=128 reference gives q = M(xs)/M(128), which depends only on x_src:
q = (128 - x_src)/(xs - x_src).
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import interp1d
from common import OUT

T = {t["idx"]: t for t in json.load(open(os.path.join(OUT, "tips.json"), encoding="utf-8")) if t["found"]}


def prof(i):
    c = np.load(os.path.join(OUT, f"cols_{i:02d}.npy"))
    U, v1, v2, ev1, ev2 = c[:, 0], c[:, 1], c[:, 2], c[:, 6], c[:, 7]
    w = v2 - v1
    e = np.hypot(ev1, ev2)
    t = T[i]["u_tip"] - U
    ok = np.isfinite(e) & (e < 0.5) & (w > 2.5) & (t > 3)
    return t[ok], w[ok], np.maximum(e[ok], 0.03)


refs = [2, 3]
results = []
for j in range(4, 19):
    for r_i in refs:
        tr, wr, er = prof(r_i)
        o = np.argsort(tr)
        f_ref = interp1d(tr[o], wr[o], bounds_error=False, fill_value=np.nan)
        tj, wj, ej = prof(j)
        for free_t0 in (False, True):
            def res(p):
                q = p[0]; t0 = p[1] if free_t0 else 0.0
                pred = q * f_ref((tj - t0) / q)
                rr = (pred - wj) / ej
                rr[~np.isfinite(rr)] = 0.0
                return rr
            q0 = (128.0) / (T[j]["xs"])
            p0 = [q0, 0.0] if free_t0 else [q0]
            r = least_squares(res, p0)
            # keep only points inside the reference range for chi2
            n = np.sum(np.isfinite(f_ref((tj - (r.x[1] if free_t0 else 0)) / r.x[0])))
            cov = np.linalg.inv(r.jac.T @ r.jac) * max(1, np.sum(r.fun ** 2) / max(1, n - len(p0)))
            results.append(dict(j=j, ref=r_i, xs=T[j]["xs"], free=free_t0, q=r.x[0], eq=np.sqrt(cov[0, 0]), n=int(n)))

import collections
for free in (False, True):
    print(f"\n--- free tip offset: {free} ---")
    rows = [r for r in results if r["free"] == free]
    xs_u = sorted(set(r["xs"] for r in rows))
    Q, EQ, XS = [], [], []
    for xs in xs_u:
        rr = [r for r in rows if r["xs"] == xs]
        q = np.array([r["q"] for r in rr]); eq = np.array([r["eq"] for r in rr])
        qm = np.mean(q); sd = np.std(q) / np.sqrt(len(q)) if len(q) > 1 else eq[0]
        e = max(np.sqrt(1 / np.sum(1 / eq ** 2)), sd)
        Q.append(qm); EQ.append(e); XS.append(xs)
        qp = (128 + 1.367) / (xs + 1.367); qm_ = (128 - 1.278) / (xs - 1.278)
        print(f"xs={xs:5.0f}  q={qm:.5f} +- {e:.5f} (n_pts~{rr[0]['n']})   pred s=+1 (x_src=-1.37): {qp:.5f}   pred s=-1 (x_src=+1.28): {qm_:.5f}")
    Q, EQ, XS = map(np.array, (Q, EQ, XS))
    fit = least_squares(lambda p: ((128 - p[0]) / (XS - p[0]) - Q) / EQ, [0.0])
    chi2 = np.sum(fit.fun ** 2)
    e = np.sqrt(np.linalg.inv(fit.jac.T @ fit.jac)[0, 0] * max(1, chi2 / (len(XS) - 1)))
    print(f"fit x_src from shape scaling: {fit.x[0]:.2f} +- {e:.2f} mm (chi2/dof {chi2:.1f}/{len(XS)-1})")
    for xx in (-1.367, 1.278):
        c2 = np.sum((((128 - xx) / (XS - xx)) - Q) ** 2 / EQ ** 2)
        print(f"   chi2 at x_src={xx}: {c2:.1f}")
