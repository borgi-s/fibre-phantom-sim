"""Diagnostics behind the split-half rho: single V0 vs joint V0 (signal/noise powers, cross-method corr,
relative transfer per lateral frequency, 3D registration offset). Light CPU numpy.
Usage: python -I r12_splithalf_diag.py results OUT.json"""
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

R, OUT = sys.argv[1:3]


def ld(run, f):
    return np.load(os.path.join(R, run, f)).astype(np.float32)


s0, s1, sF = (ld(r, "recon.npy") for r in ("V0_r10_bg17_h0", "V0_r10_bg17_h1", "V0_r10_bg17"))
j0, j1, jF = (ld(r, "slab_V0.npy") for r in ("J4_f10_h0", "J4_f10_h1", "J4_f10"))
m = np.load(os.path.join(R, "V0_r10_bg17_h0", "mask_pass2.npy")).astype(bool)
for r in ("V0_r10_bg17_h1", "V0_r10_bg17"):
    m &= np.load(os.path.join(R, r, "mask_pass2.npy")).astype(bool)
mj = np.ones_like(m)
for r in ("J4_f10_h0", "J4_f10_h1", "J4_f10"):
    mj &= np.load(os.path.join(R, r, "V0", "mask_pass2.npy")).astype(bool)
out = {"mask_single_vox": int(m.sum()), "mask_joint_vox": int(mj.sum()), "mask_overlap_vox": int((m & mj).sum())}
core = ndi.binary_erosion(m & mj, iterations=12)
nz = s0.shape[0]
k0, k1 = int(0.15 * nz), int(0.85 * nz)


def band(v, lo, hi):
    return ndi.gaussian_filter(v, (0, lo, lo)) - ndi.gaussian_filter(v, (0, hi, hi))


def c(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


for name, (lo, hi) in {"fibre 5-30 um": (1.0, 6.0), "fine 5-15 um": (1.0, 3.0), "coarse 15-50 um": (3.0, 10.0)}.items():
    B = {k: band(v[k0:k1], lo, hi)[:, core] for k, v in
         dict(s0=s0, s1=s1, sF=sF, j0=j0, j1=j1, jF=jF).items()}
    d = {}
    for k in B:
        d[f"std_{k}"] = float(B[k].std())
    for tag, a, b in (("s", "s0", "s1"), ("j", "j0", "j1")):
        S = float(np.mean((B[a] - B[a].mean()) * (B[b] - B[b].mean())))
        N = float(np.var(B[a] - B[b]) / 2)
        d[f"{tag}_signal_power_cov"] = S
        d[f"{tag}_noise_power_halfdiff"] = N
        d[f"{tag}_rho_half"] = c(B[a], B[b])
    # cross-method: same-parity halves share V0 views (noise correlated); opposite parity = signal only
    d["corr_s0_j0_sameviews"] = c(B["s0"], B["j0"])
    d["corr_s1_j1_sameviews"] = c(B["s1"], B["j1"])
    d["corr_s0_j1_indep"] = c(B["s0"], B["j1"])
    d["corr_s1_j0_indep"] = c(B["s1"], B["j0"])
    indep = 0.5 * (d["corr_s0_j1_indep"] + d["corr_s1_j0_indep"])
    d["signal_agreement_disattenuated"] = indep / np.sqrt(d["s_rho_half"] * d["j_rho_half"])
    d["corr_sF_jF_full"] = c(B["sF"], B["jF"])
    # regression gain of joint signal on single signal (independent halves): cov(s0,j1)/cov(s0,s1)
    covx = 0.5 * (np.mean((B["s0"] - B["s0"].mean()) * (B["j1"] - B["j1"].mean()))
                  + np.mean((B["s1"] - B["s1"].mean()) * (B["j0"] - B["j0"].mean())))
    d["signal_gain_joint_over_single"] = float(covx / d["s_signal_power_cov"])
    out[name] = d

# relative transfer vs lateral frequency on the largest centred square inside core (all depths k0..k1)
cy, cx = [int(round(q)) for q in ndi.center_of_mass(core)]
h = 10
while core[cy - h - 1:cy + h + 1, cx - h - 1:cx + h + 1].all() and h < 170:
    h += 1
out["square_halfwidth_vox"] = h
win = np.outer(np.hanning(2 * h), np.hanning(2 * h)).astype(np.float32)


def spec(v):
    t = v[k0:k1, cy - h:cy + h, cx - h:cx + h]
    t = t - t.mean(axis=(1, 2), keepdims=True)
    return np.fft.fft2(t * win)


F = {k: spec(v) for k, v in dict(s0=s0, s1=s1, j0=j0, j1=j1).items()}
fy = np.fft.fftfreq(2 * h)
fr = np.sqrt(fy[:, None] ** 2 + fy[None, :] ** 2)  # cycles / voxel
edges = np.linspace(0, 0.5, 11)
rows = []
for lo_, hi_ in zip(edges[:-1], edges[1:]):
    sel = (fr >= lo_) & (fr < hi_)

    def cs(a, b):
        return float(np.real(np.mean(F[a][:, sel] * np.conj(F[b][:, sel]))))
    Ss = cs("s0", "s1")
    Sj = cs("j0", "j1")
    Sx = 0.5 * (cs("s0", "j1") + cs("s1", "j0"))
    Ns = 0.5 * float(np.mean(np.abs(F["s0"][:, sel] - F["s1"][:, sel]) ** 2)) / 2 * 2
    Nj = 0.5 * float(np.mean(np.abs(F["j0"][:, sel] - F["j1"][:, sel]) ** 2)) / 2 * 2
    period_um = 5.0 / (0.5 * (lo_ + hi_))
    rows.append({"f_cyc_per_vox": [round(lo_, 3), round(hi_, 3)], "period_um_mid": round(period_um, 1),
                 "gain_joint_vs_single (Sx/Ss)": Sx / Ss, "joint_signal_ratio (Sj/Ss)": Sj / Ss,
                 "snr_single (Ss/Ns)": Ss / Ns, "snr_joint (Sj/Nj)": Sj / Nj,
                 "noise_ratio (Nj/Ns)": Nj / Ns, "coherence_x": Sx / np.sqrt(abs(Ss * Sj))})
out["spectral"] = rows

# 3D registration: fibre-band cross-correlation of single full vs joint full (and halves) inside core box
def reg(a, b):
    A = band(a, 1.0, 6.0)[:, cy - h:cy + h, cx - h:cx + h]
    Bv = band(b, 1.0, 6.0)[:, cy - h:cy + h, cx - h:cx + h]
    A = A - A.mean()
    Bv = Bv - Bv.mean()
    X = np.fft.ifftn(np.fft.fftn(A) * np.conj(np.fft.fftn(Bv))).real
    i = np.array(np.unravel_index(np.argmax(X), X.shape))
    sh = []
    for ax, n in enumerate(X.shape):  # parabolic sub-voxel
        im = i.copy(); ip = i.copy()
        im[ax] = (i[ax] - 1) % n; ip[ax] = (i[ax] + 1) % n
        y0, ym, yp = X[tuple(i)], X[tuple(im)], X[tuple(ip)]
        den = ym - 2 * y0 + yp
        frac = 0.5 * (ym - yp) / den if den != 0 else 0.0
        v = i[ax] + frac
        if v > n / 2:
            v -= n
        sh.append(round(float(v), 3))
    return {"shift_zyx_vox (a relative to b)": sh, "peak_norm": float(X.max() / np.sqrt((A ** 2).sum() * (Bv ** 2).sum()))}


out["reg_sF_vs_jF"] = reg(sF, jF)
out["reg_s0_vs_j1"] = reg(s0, j1)
out["reg_s0_vs_s1"] = reg(s0, s1)
out["reg_j0_vs_j1"] = reg(j0, j1)
# per-depth lateral shift (2D), every 20 slices
pd = []
for k in range(10, nz - 10, 20):
    a = band(sF[k - 2:k + 3], 1.0, 6.0)[:, cy - h:cy + h, cx - h:cx + h].mean(0)
    b = band(jF[k - 2:k + 3], 1.0, 6.0)[:, cy - h:cy + h, cx - h:cx + h].mean(0)
    X = np.fft.ifft2(np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))).real
    i = np.unravel_index(np.argmax(X), X.shape)
    s = [int(q if q <= n / 2 else q - n) for q, n in zip(i, X.shape)]
    pd.append({"z": k, "dyx": s, "peak_norm": round(float(X.max() / np.sqrt((a - a.mean()).var() * (b - b.mean()).var()) / a.size), 3)})
out["reg_by_depth_sF_vs_jF"] = pd

# per-view shift tables used: single runs vs the joint's prev run
sh = {}
for r in ("V0_r10_bg17", "V0_r10_bg17_h0", "V0_r10_bg17_h1", "V0_r9_pl5_f10"):
    p = os.path.join(R, r, "shifts_total.npy")
    if os.path.exists(p):
        sh[r] = np.load(p)
ref = sh.get("V0_r9_pl5_f10")
out["shifts_total"] = {}
for r, v in sh.items():
    e = {"shape": list(v.shape), "mean_px": np.round(v.mean(0), 3).tolist(), "std_px": np.round(v.std(0), 3).tolist()}
    if ref is not None and v.shape == ref.shape:
        dd = v - ref
        e["vs_V0_r9_pl5_f10_rms_px"] = np.round(np.sqrt((dd ** 2).mean(0)), 3).tolist()
        e["vs_V0_r9_pl5_f10_max_px"] = np.round(np.abs(dd).max(0), 3).tolist()
    sh[r] = None
    out["shifts_total"][r] = e
print(json.dumps(out, indent=1, default=float))
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, default=float)
