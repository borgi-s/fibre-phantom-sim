"""Polychromatic source / filter / sensor model for the run-3 beam-hardening fits (extends the group-meeting
bh_model.py: adds anode self-filtration, W K lines, the 12 keV threshold with charge sharing, Compton
detection above threshold, CdTe K fluorescence, and a composite density scale).

All attenuation in 1/mm, energies in keV, thicknesses in mm unless stated.
"""
import numpy as np
import xraylib as xl
from scipy.special import erf

E = np.arange(5.0, 150.0, 0.5)  # Kramers is zero above the kVp (110 kV nominal)
E0 = 110.0
THR = 12.007
ME = 511.0


def murho_cp(formula, kind="total", Ev=E):
    f = {"total": xl.CS_Total_CP, "photo": xl.CS_Photo_CP, "compt": xl.CS_Compt_CP, "rayl": xl.CS_Rayl_CP}[kind]
    return np.array([f(formula, float(e)) for e in Ev])


def mix(parts, kind="total"):
    return sum(w * murho_cp(f, kind) for f, w in parts)


EGLASS = [("SiO2", 0.545), ("CaO", 0.22), ("Al2O3", 0.145), ("B2O3", 0.08), ("MgO", 0.01)]
EPOXY = "C21H24O4"
RHO_G, RHO_R = 2.58, 1.20


def mu_composite(vf=0.52, kind="total"):
    rho_c = vf * RHO_G + (1 - vf) * RHO_R
    wg = vf * RHO_G / rho_c
    return (mix(EGLASS, kind) * wg + murho_cp(EPOXY, kind) * (1 - wg)) * rho_c / 10.0


MU_C = mu_composite()
MU_AL = murho_cp("Al") * 2.70 / 10.0
MU_W = murho_cp("W") * 19.3 / 10.0
MU_BE = murho_cp("Be") * 1.85 / 10.0
MU_AIR = mix([("N2", 0.755), ("O2", 0.232), ("Ar", 0.013)]) * 1.205e-3 / 10.0
AIR_MM = 1124.46 - 30.0  # source to detector minus the bar


def source(tW_um=0.0, fK=0.0, kvp=None):
    """Thick-target Kramers photons per keV (E0 - E)/E, anode self-filtration exp(-mu_W tW), plus W K lines
    (fraction fK of the bremsstrahlung photons above threshold, placed in the nearest bins)."""
    e0 = E0 if kvp is None else kvp
    N = np.clip(e0 - E, 0, None) / E
    if e0 < 69.6:
        fK = 0.0
    N = N * np.exp(-MU_W * tW_um * 1e-3)
    if fK > 0:
        lines = {57.98: 0.29, 59.32: 0.50, 67.24: 0.17, 69.07: 0.04}
        tot = N[E > THR].sum()
        for el, fr in lines.items():
            i = np.argmin(np.abs(E - el))
            N[i] += fK * tot * fr * np.exp(-MU_W[i] * tW_um * 1e-3)
    return N


def filters(tAl=0.0, tBe=0.2):
    return np.exp(-MU_AL * tAl - MU_BE * tBe - MU_AIR * AIR_MM)


def _cs_mult(Edep, sigma_um, pitch=55.0, nmc=4000, seed=0):
    """Mean number of pixels above threshold for a deposit Edep with a Gaussian charge cloud of sigma at a uniform
    random position in the pixel (3 x 3 neighbourhood, separable erf fractions)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, pitch, nmc)
    y = rng.uniform(0, pitch, nmc)
    if sigma_um <= 0:
        return np.where(Edep > THR, 1.0, 0.0)

    def frac(u):
        edges = np.array([-pitch, 0.0, pitch, 2 * pitch])
        c = 0.5 * (1 + erf((edges[None, :] - u[:, None]) / (np.sqrt(2) * sigma_um)))
        return np.diff(c, axis=1)  # (nmc, 3)

    fx, fy = frac(x), frac(y)
    f = fx[:, :, None] * fy[:, None, :]  # (nmc, 3, 3)
    out = np.zeros_like(np.atleast_1d(Edep), dtype=float)
    for i, e in enumerate(np.atleast_1d(Edep)):
        out[i] = np.mean(np.sum(f * e > THR, axis=(1, 2)))
    return out


def compton_frac_above(Ev, thr=THR):
    """Fraction of Compton events (Klein-Nishina) whose recoil electron energy exceeds thr."""
    th = np.linspace(0, np.pi, 721)
    out = np.zeros_like(Ev)
    for i, e in enumerate(Ev):
        k = e / ME
        ep = e / (1 + k * (1 - np.cos(th)))
        T = e - ep
        r = ep / e
        dsig = 0.5 * r ** 2 * (r + 1 / r - np.sin(th) ** 2) * np.sin(th)
        out[i] = np.trapz(dsig * (T > thr), th) / np.trapz(dsig, th)
    return out


def sensor(kind, thick_mm=None, sigma_um=8.0, p_fl=0.5, cos_inc=1.0):
    """Detected counts per incident photon vs E (12 keV threshold): photoabsorption probability x charge-sharing
    multiplicity (+ CdTe K fluorescence re-absorbed in another pixel with probability p_fl), plus Compton events
    with recoil > threshold. cos_inc < 1: oblique incidence (longer sensor path)."""
    if kind == "Si":
        t = 0.3 if thick_mm is None else thick_mm
        rho, form = 2.33, "Si"
    else:
        t = 1.0 if thick_mm is None else thick_mm
        rho, form = 5.85, "CdTe"
    t = t / cos_inc
    mph = murho_cp(form, "photo") * rho / 10.0
    mco = murho_cp(form, "compt") * rho / 10.0
    mtot = murho_cp(form, "total") * rho / 10.0
    pint = 1 - np.exp(-mtot * t)
    pph = pint * mph / mtot
    pco = pint * mco / mtot
    m_full = _cs_mult(E, sigma_um)
    det = pph * m_full
    if kind == "CdTe":
        # K-shell fraction of photoabsorption above the Cd (26.71) / Te (31.81) K edges, yield ~0.85
        det = np.zeros_like(E)
        for i, e in enumerate(E):
            fk_cd = 0.5 * (1 - 1 / 7.0) if e > 26.71 else 0.0
            fk_te = 0.5 * (1 - 1 / 6.5) if e > 31.81 else 0.0
            pf_cd, pf_te = 0.84 * fk_cd, 0.875 * fk_te
            p0 = 1 - pf_cd - pf_te
            m = p0 * m_full[i]
            for pf, ek in ((pf_cd, 23.2), (pf_te, 27.5)):
                if pf > 0:
                    m += pf * (_cs_mult(np.array([e - ek]), sigma_um)[0] + p_fl * _cs_mult(np.array([ek]), sigma_um)[0])
            det[i] = pph[i] * m
    det = det + pco * compton_frac_above(E)
    return det


def _kn_sample(e, n, rng):
    """Klein-Nishina recoil-electron energies for photon energy e (rejection sampling on cos theta)."""
    k = e / ME
    out = np.empty(0)
    while out.size < n:
        c = rng.uniform(-1, 1, 4 * n)
        r = 1 / (1 + k * (1 - c))
        f = 0.5 * r ** 2 * (r + 1 / r - (1 - c ** 2))
        keep = rng.uniform(0, 1, c.size) < f
        out = np.concatenate([out, e * (1 - r[keep])])
    return out[:n]


def sensor_hits(kind, sigma_um=8.0, p_fl=0.5, thick_mm=None, cos_inc=1.0, nmc=3000, seed=0, pitch=55.0):
    """Per incident photon of energy E: expected number of pixel hits above threshold (h) and expected summed
    deposited energy in those hits (e), for photoabsorption (+ CdTe K fluorescence, re-absorbed in another
    pixel with probability p_fl) and Compton (recoil electron) events, with Gaussian charge sharing sigma_um.
    Returns h(E), e(E); e / h of a spectrum is the mean deposited energy per hit (the iToT/Event proxy)."""
    rng = np.random.default_rng(seed)
    if kind == "Si":
        t, rho, form = (0.3 if thick_mm is None else thick_mm), 2.33, "Si"
    else:
        t, rho, form = (1.0 if thick_mm is None else thick_mm), 5.85, "CdTe"
    t = t / cos_inc
    mph = murho_cp(form, "photo") * rho / 10.0
    mco = murho_cp(form, "compt") * rho / 10.0
    mtot = murho_cp(form, "total") * rho / 10.0
    pint = 1 - np.exp(-mtot * t)
    pph, pco = pint * mph / mtot, pint * mco / mtot
    x = rng.uniform(0, pitch, nmc)
    y = rng.uniform(0, pitch, nmc)
    edges = np.array([-pitch, 0.0, pitch, 2 * pitch])
    if sigma_um > 0:
        fx = np.diff(0.5 * (1 + erf((edges[None, :] - x[:, None]) / (np.sqrt(2) * sigma_um))), axis=1)
        fy = np.diff(0.5 * (1 + erf((edges[None, :] - y[:, None]) / (np.sqrt(2) * sigma_um))), axis=1)
        f = (fx[:, :, None] * fy[:, None, :]).reshape(nmc, 9)
    else:
        f = np.zeros((nmc, 9))
        f[:, 4] = 1.0

    def cluster(dep):
        """dep: (nmc,) deposits -> mean hits, mean summed hit energy."""
        d = f * np.asarray(dep)[:, None]
        m = d > THR
        return m.sum(1).mean(), (d * m).sum(1).mean()

    h = np.zeros_like(E)
    e = np.zeros_like(E)
    for i, en in enumerate(E):
        ones = np.full(nmc, en)
        if kind == "CdTe":
            fk_cd = 0.5 * (1 - 1 / 7.0) if en > 26.71 else 0.0
            fk_te = 0.5 * (1 - 1 / 6.5) if en > 31.81 else 0.0
            pf = {23.2: 0.84 * fk_cd, 27.5: 0.875 * fk_te}
            p0 = 1 - sum(pf.values())
            hh, ee = cluster(ones)
            hp, ep = p0 * hh, p0 * ee
            for ek, pk in pf.items():
                if pk > 0:
                    h1, e1 = cluster(ones - ek)
                    h2, e2 = cluster(np.full(nmc, ek))
                    hp += pk * (h1 + p_fl * h2)
                    ep += pk * (e1 + p_fl * e2)
        else:
            hp, ep = cluster(ones)
        hc, ec = cluster(_kn_sample(en, nmc, rng))
        h[i] = pph[i] * hp + pco[i] * hc
        e[i] = pph[i] * ep + pco[i] * ec
    return h, e


def T_of_L(w, L, s=1.0, mu=None):
    mu = MU_C if mu is None else mu
    L = np.atleast_1d(L)
    return (w[None, :] * np.exp(-s * mu[None, :] * L[:, None])).sum(1) / w.sum()


def mean_edep(w):
    return float((w * E).sum() / w.sum())
