"""Detector check after the remount (carbon run, 2026-11-25).

Reads the images written by the SPEC macros in plenoptic_carbon.mac
(cf_flat5, cf_detcheck) from a data folder or a zip, plus their .dsc and
ADVACAM_LOG poslogs, and compares them with a pre-remount reference
(default: the five 60 s CTHFlat_post flats that end the helical CT, 2026-11-24).

Usage (3d_recon interpreter, KMP_DUPLICATE_LIB_OK=TRUE):
    detcheck.py <data folder or zip> [--labels lo hi] [--ref <zip or folder>]
                [--ref-tag CtrlFlat] [--out <dir>]

Conventions (runs 1 to 3, CT 261120): Event arrays are [row, col], rows =
horizontal (ys), cols = vertical (zs); +ys moves content to +rows, +zs to
+cols. "Displacement" below is the content shift from r0 to the stepped image.
"""
import argparse
import json
import os
import re
import sys
import zipfile

import numpy as np
from scipy import ndimage
from scipy.signal.windows import tukey

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PIX = 0.055  # mm
N = 256
S_PINCAL = 1124.46  # mm, M = S/(xs + a), pin-cal refit 2026-10-08 (motor units)
A_PINCAL = 1.37  # mm, source at xs = -1.37 (sample offset adds to it)
# Last images before the detector remount: helical CT flats, Tue 2026-11-24 08:04-08:09,
# xs 141, xd 1170 (dial 780), yd 0 (dial 223.96), zd 0 (dial 273.8025), 110 kV, 20 uA, 12 keV.
DEFAULT_REF = os.path.join(os.environ.get("USERPROFILE", ""), "Downloads", "261123_ct_rod_helical (1).zip")

EVENT_RE = re.compile(
    r"^(?P<tag>.+?)_e(?P<exp>\d+)s_(?P<date>\d\d(?:_\d\d){5})(?:_(?P<fr>\d\d))?_Event\.txt$"
)


# ------------------------------------------------------------------ file access
class Source:
    """A data folder or a zip, addressed by relative names with '/' separators."""

    def __init__(self, path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.lower().endswith(".zip") else None
        if self.zip is not None:
            self._names = [n for n in self.zip.namelist() if not n.endswith("/")]
        else:
            self._names = []
            for d, _, fs in os.walk(path):
                for f in fs:
                    self._names.append(os.path.relpath(os.path.join(d, f), path).replace("\\", "/"))

    def names(self):
        return self._names

    def text(self, name):
        if self.zip is not None:
            return self.zip.read(name).decode("utf-8", errors="replace")
        with open(os.path.join(self.path, name), "r", encoding="utf-8", errors="replace") as f:
            return f.read()


def index_images(src):
    """{(tag, date): {'exp': s, 'frames': [names], 'dsc': name|None, 'poslog': name|None}}"""
    imgs = {}
    poslogs = {}
    for n in src.names():
        b = n.rsplit("/", 1)[-1]
        if b.endswith(".poslog"):
            poslogs[b[: -len(".poslog")]] = n
            continue
        m = EVENT_RE.match(b)
        if m:
            key = (m.group("tag"), m.group("date"))
            e = imgs.setdefault(key, {"exp": float(m.group("exp")), "frames": [], "dsc": None})
            e["frames"].append(n)
    names = set(src.names())
    for (tag, date), e in imgs.items():
        e["frames"].sort()
        d = e["frames"][0] + ".dsc"
        e["dsc"] = d if d in names else None
        e["poslog"] = poslogs.get(f"{tag}_e{int(e['exp']):02d}s_{date}")
    return imgs


def latest(imgs, tag):
    """Newest image with exactly this tag (dates sort as yy_mm_dd_hh_mm_ss)."""
    keys = sorted(k for k in imgs if k[0] == tag)
    return imgs[keys[-1]] if keys else None


def combined(imgs, tag):
    """All images with this tag summed into one entry (exposure summed)."""
    keys = sorted(k for k in imgs if k[0] == tag)
    if not keys:
        return None
    e = dict(imgs[keys[0]])
    e["frames"] = [f for k in keys for f in imgs[k]["frames"]]
    e["exp"] = sum(imgs[k]["exp"] for k in keys)
    return e


def read_counts(src, entry):
    """Summed 256 x 256 counts over all frames of an image."""
    tot = np.zeros((N, N), np.float64)
    for n in entry["frames"]:
        a = np.array(src.text(n).split(), dtype=np.int64)
        assert a.size == N * N, (n, a.size)
        tot += a.reshape(N, N)
    return tot


def read_dsc(src, name):
    out = {}
    if name is None:
        return out
    lines = src.text(name).splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r'^"([^"]+)"', ln)
        if m and i + 2 < len(lines):
            out[m.group(1)] = lines[i + 2].strip()
    return out


def read_poslog(src, name):
    out = {"motors": {}}
    if name is None:
        return out
    for ln in src.text(name).splitlines():
        if ":" in ln and not re.match(r"^\w+ -?[\d.]+ -?[\d.]+\s*$", ln):
            k, v = ln.split(":", 1)
            out[k.strip()] = v.strip()
            continue
        p = ln.split()
        if len(p) == 3:
            try:
                out["motors"][p[0]] = (float(p[1]), float(p[2]))
            except ValueError:
                pass
    return out


def uA(pl):
    try:
        return float(pl.get("Source setpoint current [muA]", "nan"))
    except ValueError:
        return float("nan")


def motor(pl, mne):
    return pl["motors"].get(mne, (float("nan"), float("nan")))[0]


# ------------------------------------------------------------------ image tools
def dead_mask(*imgs):
    m = np.zeros((N, N), bool)
    for a in imgs:
        m |= a <= 0
    return m


def prep(img, flat, mask):
    """High-passed, windowed log transmission for registration."""
    if flat is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = img / flat
    else:
        t = img / ndimage.gaussian_filter(img, 25)
    t = np.where(mask | ~np.isfinite(t) | (t <= 0), np.nan, t)
    lt = -np.log(t)
    med = ndimage.median_filter(np.nan_to_num(lt, nan=np.nanmedian(lt)), 5)
    lt = np.where(np.isnan(lt), med, lt)
    # smoothing suppresses the pixel-level pattern shared by every image (flat
    # noise, pixel gains), which otherwise gives a correlation peak at zero shift
    return ndimage.gaussian_filter(lt, 1.5) - ndimage.gaussian_filter(lt, 30)


WIN = np.outer(tukey(N, 0.3), tukey(N, 0.3))


def displacement(ref, mov, expect_px):
    """Content shift (drow, dcol) in px from ref to mov (prep() images).

    Coarse: windowed cross-correlation; when a shift of > 8 px is expected, the
    zero-shift neighbourhood (radius 3 px, the shared fixed pattern) is
    excluded. Then 4 residual passes: mov is shifted back by the estimate and
    re-registered within +-4 px, which removes the bias of the fixed window
    towards zero shift."""
    d, peak = _xcorr(ref * WIN, mov * WIN, 3.0 if expect_px > 8 else None, None)
    ones = np.ones((N, N))
    for _ in range(4):
        back = ndimage.shift(mov, -d, order=3, mode="constant", cval=0.0)
        valid = ndimage.shift(ones, -d, order=1, mode="constant", cval=0.0) > 0.999
        w = WIN * valid
        r, _ = _xcorr(ref * w, back * w, None, 4.0)
        d = d + r
        if np.hypot(*r) < 0.005:
            break
    return d, peak


def _xcorr(ref, mov, exclude_r, search_r):
    """Integer peak of the cross-correlation + 3-point parabola per axis.
    exclude_r: ignore |k| <= exclude_r; search_r: only |k| <= search_r."""
    cc = np.real(np.fft.ifft2(np.conj(np.fft.fft2(ref)) * np.fft.fft2(mov)))
    cc = np.fft.fftshift(cc)
    c0 = N // 2
    rr, ccol = np.mgrid[0:N, 0:N]
    rad = np.hypot(rr - c0, ccol - c0)
    cc_s = cc
    if exclude_r is not None:
        cc_s = np.where(rad <= exclude_r, cc.min(), cc_s)
    if search_r is not None:
        cc_s = np.where(rad > search_r, cc.min(), cc_s)
    k = np.unravel_index(int(np.argmax(cc_s)), cc.shape)
    sub = []
    for ax in (0, 1):
        idx = list(k)
        lo, hi = list(k), list(k)
        lo[ax] -= 1
        hi[ax] += 1
        ym, y0, yp = cc[tuple(lo)], cc[tuple(idx)], cc[tuple(hi)]
        den = ym - 2 * y0 + yp
        sub.append(0.5 * (ym - yp) / den if den != 0 else 0.0)
    d = np.array([k[0] - c0 + sub[0], k[1] - c0 + sub[1]], float)
    peak2 = np.sort(cc_s.ravel())[-1] / (np.abs(np.median(cc)) + cc.std())
    return d, float(peak2)


def angle_deg(v, axis):
    """Rotation of vector v from +rows (axis 'y') or +cols (axis 'z'), degrees."""
    if axis == "y":
        return float(np.degrees(np.arctan2(v[1], v[0])))
    return float(np.degrees(np.arctan2(-v[0], v[1])))


# ------------------------------------------------------------------ checks
def check_settings(src, imgs, ref_src, ref_entry):
    any_e = next(iter(sorted(imgs.items())))[1]
    new = read_dsc(src, any_e["dsc"])
    ref = read_dsc(ref_src, ref_entry["dsc"]) if ref_entry else {}
    rep = {}
    for k in ("ChipboardID", "Threshold", "HV", "DACs", "Pixet version", "Mpx type"):
        rep[k] = {"new": new.get(k), "ref": ref.get(k), "same": new.get(k) == ref.get(k)}
    pl_new = read_poslog(src, any_e["poslog"])
    pl_ref = read_poslog(ref_src, ref_entry["poslog"]) if ref_entry else {"motors": {}}
    offs = {}
    for mne in ("xs", "xd", "ys", "zs", "yd", "zd", "tzs", "s1hg", "s1vg", "s1hp", "s1vp"):
        if mne in pl_new["motors"] and mne in pl_ref["motors"]:
            un, dn = pl_new["motors"][mne]
            ur, dr = pl_ref["motors"][mne]
            offs[mne] = {"user_minus_dial_new": un - dn, "user_minus_dial_ref": ur - dr,
                         "offset_change": (un - dn) - (ur - dr), "new_user": un, "ref_user": ur}
    src_keys = ("Source setpoint voltage [kV]", "Source setpoint current [muA]",
                "Threshold [a.u or keV]", "Detector mode [1 = normal; 2 = data driven; 3 = spectral imaging; 4 = subpixel]")
    rep["source"] = {k: {"new": pl_new.get(k), "ref": pl_ref.get(k)} for k in src_keys}
    rep["motor_offsets"] = offs
    return rep


def flat_stats(img, exp, cur):
    c = img[64:192, 64:192]
    good = img > 0
    lf = np.log(np.where(good, ndimage.median_filter(img, 7), np.nan))
    r, cc = np.mgrid[0:N, 0:N]
    ok = np.isfinite(lf) & good
    A = np.c_[np.ones(ok.sum()), r[ok], cc[ok]]
    coef, *_ = np.linalg.lstsq(A, lf[ok], rcond=None)
    g = coef[1:] * 255  # log change across the sensor
    return {
        "median_counts": float(np.median(c)),
        "counts_per_s_per_uA": float(np.median(c) / exp / cur) if cur == cur else None,
        "dead_px": int((img <= 0).sum()),
        "dark_frac_lt20pct": float((img < 0.2 * np.median(c)).mean()),
        "grad_row_pct": float(100 * g[0]),
        "grad_col_pct": float(100 * g[1]),
        "grad_angle_deg": float(np.degrees(np.arctan2(g[1], g[0]))),
    }


def check_flats(src, imgs, label, ref_src, ref_entry):
    rep = {}
    figs = {}
    for key in ("c", "mm", "pm", "mp", "pp"):
        e = latest(imgs, f"DCFlat_{label}_{key}")
        if e is None:
            continue
        a = read_counts(src, e)
        pl = read_poslog(src, e["poslog"])
        rep[key] = flat_stats(a, e["exp"], uA(pl))
        rep[key]["yd"], rep[key]["zd"] = motor(pl, "yd"), motor(pl, "zd")
        figs[key] = a / e["exp"]
    if ref_entry is not None:
        a = read_counts(ref_src, ref_entry)
        pl = read_poslog(ref_src, ref_entry["poslog"])
        rep["ref"] = flat_stats(a, ref_entry["exp"], uA(pl))
        figs["ref"] = a / ref_entry["exp"]
        if "c" in figs:
            dn, dr = figs["c"] <= 0, figs["ref"] <= 0
            rep["dead_jaccard_vs_ref"] = float((dn & dr).sum() / max(1, (dn | dr).sum()))
            if rep["c"]["counts_per_s_per_uA"] and rep["ref"]["counts_per_s_per_uA"]:
                rep["flux_ratio_new_over_ref"] = rep["c"]["counts_per_s_per_uA"] / rep["ref"]["counts_per_s_per_uA"]
            rep["grad_angle_change_deg"] = float(
                (rep["c"]["grad_angle_deg"] - rep["ref"]["grad_angle_deg"] + 180) % 360 - 180)
    c = rep.get("c", {}).get("median_counts")
    for key in ("mm", "pm", "mp", "pp"):
        if key in rep and c:
            rep[key]["corner_over_centre"] = rep[key]["median_counts"] / c
    return rep, figs


def check_steps(src, imgs, label):
    e0 = latest(imgs, f"DC_{label}_r0")
    if e0 is None:
        return None, None
    flat_e = latest(imgs, f"DCFlat_{label}_c")
    flat = read_counts(src, flat_e) / flat_e["exp"] if flat_e else None
    a0 = read_counts(src, e0)
    p0 = read_poslog(src, e0["poslog"])
    mask = dead_mask(a0, flat) if flat is not None else dead_mask(a0)
    ref = prep(a0 / e0["exp"], flat, mask)
    out = {"xs": motor(p0, "xs"), "steps": {}}
    for key in ("r1", "r2", "ysp", "ysm", "zsp", "zsm", "ydp", "ydm", "zdp", "zdm"):
        e = latest(imgs, f"DC_{label}_{key}")
        if e is None:
            continue
        a = read_counts(src, e)
        p = read_poslog(src, e["poslog"])
        mv = {m: motor(p, m) - motor(p0, m) for m in ("ys", "zs", "yd", "zd")}
        m_nom = S_PINCAL / (out["xs"] + A_PINCAL)
        expect = max(m_nom * np.hypot(mv["ys"], mv["zs"]), np.hypot(mv["yd"], mv["zd"])) / PIX
        d, err = displacement(ref, prep(a / e["exp"], flat, mask | (a <= 0)), expect)
        out["steps"][key] = {"disp_px": d.tolist(), "peak": err, "expect_px": float(expect), "motor_delta": mv}
    s = out["steps"]

    def pair(kp, km, mne):
        if kp not in s or km not in s:
            return None
        dv = np.subtract(s[kp]["disp_px"], s[km]["disp_px"])
        dm = s[kp]["motor_delta"][mne] - s[km]["motor_delta"][mne]
        return dv, dm

    res = {}
    for mne, kp, km, ax in (("ys", "ysp", "ysm", "y"), ("zs", "zsp", "zsm", "z")):
        pr = pair(kp, km, mne)
        if pr:
            dv, dm = pr
            res[mne] = {"px_per_mm": (dv / dm).tolist(), "M": float(np.hypot(*dv) * PIX / abs(dm)),
                        "roll_deg": angle_deg(dv / dm, ax)}
    for mne, kp, km, ax in (("yd", "ydp", "ydm", "y"), ("zd", "zdp", "zdm", "z")):
        pr = pair(kp, km, mne)
        if pr:
            dv, dm = pr
            v = dv / dm
            ang = angle_deg(-v, ax)  # content moves against the detector
            res[mne] = {"px_per_mm": v.tolist(), "scale": float(np.hypot(*v) * PIX),
                        "roll_deg": ang}
    for mne_s, mne_d in (("ys", "yd"), ("zs", "zd")):
        if mne_s in res and mne_d in res:
            us = np.asarray(res[mne_s]["px_per_mm"]) / res[mne_s]["M"]  # per mm at the detector
            ud = np.asarray(res[mne_d]["px_per_mm"])
            # grid corner: detector +190 mm, sample +190/M; in-focus point should not move
            res[f"{mne_s}{mne_d}_corner_residual_px"] = (190 * (us + ud)).tolist()
    res["repeat_px"] = {k: s[k]["disp_px"] for k in ("r1", "r2") if k in s}
    out["result"] = res
    return out, (a0, flat)


def verdict(settings, flats, steps):
    lines, stop = [], False

    def flag(ok, msg, hard=True):
        nonlocal stop
        lines.append(("OK   " if ok else ("STOP " if hard else "NOTE ")) + msg)
        if not ok and hard:
            stop = True

    for k in ("ChipboardID", "HV", "Threshold", "DACs"):
        v = settings.get(k, {})
        if v.get("ref") is not None:
            flag(v["same"], f"{k}: new {v['new']} ref {v['ref']}", hard=(k != "DACs"))
    for mne, o in settings.get("motor_offsets", {}).items():
        if abs(o["offset_change"]) > 1e-3:
            flag(False, f"{mne}: user-dial offset changed by {o['offset_change']:+.4f} (motor redefined?)",
                 hard=mne in ("xd", "yd", "zd"))
    for lab, f in flats.items():
        if "flux_ratio_new_over_ref" in f:
            r = f["flux_ratio_new_over_ref"]
            flag(0.9 < r < 1.1, f"[{lab}] centre flat counts/s/uA new/ref = {r:.3f} (1 % <-> 0.5 % in distance; also filter/kV)")
        if "grad_angle_change_deg" in f:
            g = f["grad_angle_change_deg"]
            flag(abs(g) < 20, f"[{lab}] flat gradient direction changed by {g:+.1f} deg (90/180 = detector rotated)")
        if "dead_jaccard_vs_ref" in f:
            flag(f["dead_jaccard_vs_ref"] > 0.5, f"[{lab}] dead-pixel overlap with ref {f['dead_jaccard_vs_ref']:.2f}", hard=False)
        for key in ("mm", "pm", "mp", "pp"):
            if key in f:
                cc = f[key].get("corner_over_centre", float("nan"))
                flag(cc > 0.5 and f[key]["dark_frac_lt20pct"] < 0.02,
                     f"[{lab}] corner {key} flat/centre {cc:.2f}, dark px {100 * f[key]['dark_frac_lt20pct']:.1f} %")
    Ms = {}
    for lab, st in steps.items():
        r = st["result"]
        if "ys" in r:
            v = r["ys"]["px_per_mm"]
            flag(v[0] > 0 and abs(r["ys"]["roll_deg"]) < 45, f"[{lab}] +ys -> +rows (got {v[0]:+.1f}, {v[1]:+.1f} px/mm)")
            flag(abs(r["ys"]["roll_deg"]) < 0.5, f"[{lab}] roll vs ys {r['ys']['roll_deg']:+.3f} deg", hard=False)
        if "zs" in r:
            v = r["zs"]["px_per_mm"]
            flag(v[1] > 0 and abs(r["zs"]["roll_deg"]) < 45, f"[{lab}] +zs -> +cols (got {v[0]:+.1f}, {v[1]:+.1f} px/mm)")
            flag(abs(r["zs"]["roll_deg"]) < 0.5, f"[{lab}] roll vs zs {r['zs']['roll_deg']:+.3f} deg", hard=False)
        if "ys" in r and "zs" in r:
            an = r["zs"]["M"] / r["ys"]["M"]
            flag(abs(an - 1) < 0.01, f"[{lab}] M ys {r['ys']['M']:.3f}, zs {r['zs']['M']:.3f} (ratio {an:.4f})", hard=False)
            Ms[lab] = (st["xs"], 0.5 * (r["ys"]["M"] + r["zs"]["M"]))
        for d in ("yd", "zd"):
            if d in r:
                flag(abs(r[d]["scale"] - 1) < 0.01, f"[{lab}] {d} step scale {r[d]['scale']:.4f} (1 = 55 um pixel x motor ok), roll {r[d]['roll_deg']:+.3f} deg")
        for k in ("ysyd_corner_residual_px", "zszd_corner_residual_px"):
            if k in r:
                v = np.asarray(r[k])
                flag(np.hypot(*v) < 5, f"[{lab}] in-focus point at a grid corner moves {v[0]:+.1f}, {v[1]:+.1f} px ({k[:4]})", hard=False)
        for k, v in r.get("repeat_px", {}).items():
            flag(np.hypot(*v) < 0.5, f"[{lab}] repeat {k} vs r0: {v[0]:+.2f}, {v[1]:+.2f} px", hard=False)
    if len(Ms) >= 2:
        (x1, m1), (x2, m2) = sorted(Ms.values())
        S = m1 * m2 * (x2 - x1) / (m1 - m2)
        a = S / m1 - x1
        lines.append(f"INFO two-xs fit: xs {x1:.2f} M {m1:.3f}, xs {x2:.2f} M {m2:.3f} -> S {S:.1f} mm (pin-cal {S_PINCAL}), a {a:.2f} mm (pin-cal {A_PINCAL} + sample offset)")
        flag(abs(S - S_PINCAL) < 6, f"SDD-like S changed by {S - S_PINCAL:+.1f} mm")
    lines.append("GO" if not stop else "STOP: resolve the STOP lines before the run")
    return lines


def figure(path, flats_figs, steps_imgs):
    keys = [k for k in ("ref", "c", "mm", "pm", "mp", "pp") if k in flats_figs]
    n = len(keys) + (1 if "ref" in flats_figs and "c" in flats_figs else 0) + len(steps_imgs)
    if n == 0:
        return
    fig, axs = plt.subplots(1, n, figsize=(3.2 * n, 3.4), squeeze=False)
    i = 0
    for k in keys:
        a = flats_figs[k]
        axs[0, i].imshow(a.T, origin="lower", cmap="gray", vmin=0, vmax=np.percentile(a, 99.5))
        axs[0, i].set_title(f"flat {k} (cts/s)")
        i += 1
    if "ref" in flats_figs and "c" in flats_figs:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = flats_figs["c"] / flats_figs["ref"]
        r = r / np.nanmedian(r[64:192, 64:192])
        axs[0, i].imshow(r.T, origin="lower", cmap="RdBu_r", vmin=0.8, vmax=1.2)
        axs[0, i].set_title("new / ref (norm.)")
        i += 1
    for lab, (a0, flat) in steps_imgs.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            t = a0 / flat if flat is not None else a0
        t = np.where(np.isfinite(t), t, np.nan)
        axs[0, i].imshow(t.T, origin="lower", cmap="gray",
                         vmin=np.nanpercentile(t, 1), vmax=np.nanpercentile(t, 99))
        axs[0, i].set_title(f"DC_{lab}_r0")
        i += 1
    for ax in axs[0]:
        ax.set_xlabel("row (ys)")
        ax.set_ylabel("col (zs)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--labels", nargs="+", default=["lo", "hi"])
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--ref-tag", default="CTHFlat_post")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    src = Source(a.data)
    imgs = index_images(src)
    if not imgs:
        sys.exit(f"no *_Event.txt images in {a.data}")
    ref_src, ref_entry = None, None
    if a.ref and os.path.exists(a.ref):
        ref_src = Source(a.ref)
        ref_entry = combined(index_images(ref_src), a.ref_tag)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.data)), "detcheck_out")
    os.makedirs(out, exist_ok=True)

    settings = check_settings(src, imgs, ref_src, ref_entry)
    flats, steps, ffigs, simgs = {}, {}, {}, {}
    for lab in a.labels:
        fr, ff = check_flats(src, imgs, lab, ref_src, ref_entry)
        if fr:
            flats[lab] = fr
            if not ffigs:
                ffigs = ff  # figure shows the first label's flats
        st, im = check_steps(src, imgs, lab)
        if st:
            steps[lab] = st
            simgs[lab] = im
    lines = verdict(settings, flats, steps)
    rep = {"settings": settings, "flats": flats, "steps": steps, "verdict": lines}
    with open(os.path.join(out, "detcheck.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, default=float)
    figure(os.path.join(out, "detcheck.png"), ffigs, simgs)
    print(f"images: {len(imgs)}; reference: {a.ref if ref_entry else 'none'}")
    for lab, st in steps.items():
        for k, v in st["result"].items():
            print(f"  [{lab}] {k}: {v}")
    print("\n".join(lines))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
