"""Advacam frame + poslog loading and per-position flat-field pairing (port of notebook cell 8).

Layout produced by adv_plenoptics_scan_perpos_flat.mac, one block per xs (SOD) plane:

    [centre pre-flat]  [N_PROJ projections]  [N_PROJ per-position flats]  [centre post-flat]

Per-position flat k belongs to projection k ONLY AFTER BOTH CENTRE FLATS ARE REMOVED. The
(yd,zd) match is hard-asserted. A dataset may record the per-position grid for one plane
only; planes without a grid reuse the donor's, optionally rescaled by their own centre
flats to absorb beam drift.
"""
from __future__ import annotations

import glob
import os
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PlenopticData:
    scans_by_xs: dict
    flats_by_xs: dict
    dead: np.ndarray
    unique_xs: list
    diag: dict = field(default_factory=dict)


def img_stem(fp):
    b = os.path.basename(fp)
    return b[:-len("_Event.txt")] if b.endswith("_Event.txt") else os.path.splitext(b)[0]


def parse_poslog(path, num_header_lines=15):
    row = {}
    with open(path) as f:
        for _ in range(num_header_lines):
            next(f)
        for line in f:
            p = line.split()
            if not p:
                continue
            row[p[0]] = list(map(float, p[1:]))
            if line.startswith("s1vg"):
                break
    return row


def read_frame(path, shape=(256, 256)):
    """Whitespace-delimited integer counts. Equivalent to np.loadtxt for this fixed
    format but roughly 40x faster, which matters at 2213 frames."""
    with open(path, "rb") as fh:
        a = np.array(fh.read().split(), dtype=np.float32)
    if a.size != shape[0] * shape[1]:
        raise ValueError(f"{path}: {a.size} values, expected {shape[0] * shape[1]}")
    return a.reshape(shape)


def find_img_dir(root, dataset, pattern, override=None):
    if override:
        return override
    base = os.path.join(root, dataset)
    for c in (os.path.join(base, dataset), base):  # unzip often doubles the folder
        if glob.glob(os.path.join(c, pattern)):
            return c
    for dirpath, _, _ in os.walk(base):
        if glob.glob(os.path.join(dirpath, pattern)):
            return dirpath
    raise FileNotFoundError(f"no files matching {pattern} under {base}. "
                            "Set img_dir_override to the folder holding the images.")


def find_log_dir(img_dir):
    """Poslogs live in ADVACAM_LOG next to the images, or in the image folder itself."""
    log_dir = os.path.join(img_dir, "ADVACAM_LOG")
    return log_dir if os.path.isdir(log_dir) else img_dir


def inpaint_image(image, mask):
    """Fill dead pixels (mask != 0) with cv2 TELEA inpainting, radius 5 (notebook cell 5)."""
    import cv2

    return cv2.inpaint(image, mask.astype(np.uint8), inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def load_plenoptic_with_flats(img_dir, log_dir, img_pattern,
                              std_thr=1000.0, dead_lo=0.25, dead_hi=4.0, dead_max_frac=0.05,
                              flat_donor=None, drift_rescale=True, drift_ref="post",
                              frame_shape=(256, 256)):
    if drift_ref not in ("pre", "post", "mean", "openbeam"):
        raise ValueError(f"drift_ref must be pre|post|mean|openbeam, got {drift_ref!r}")
    H, W = frame_shape
    img_files = glob.glob(os.path.join(img_dir, img_pattern))
    log_by_stem = {os.path.basename(f)[:-len(".poslog")]: f
                   for f in glob.glob(os.path.join(log_dir, "*.poslog"))}
    pairs = [(img_stem(f), f, log_by_stem[img_stem(f)])
             for f in img_files if img_stem(f) in log_by_stem]
    pairs.sort(key=lambda t: t[0])  # stem sorts chronologically = acq order
    print(f"images={len(img_files)}  poslogs={len(log_by_stem)}  paired={len(pairs)}  "
          f"images_without_log={len(img_files) - len(pairs)}  "
          f"logs_without_image={len(log_by_stem) - len(pairs)}")
    assert pairs, "0 pairs, stems did not match; check image vs poslog filenames"

    n = len(pairs)
    imgs = np.zeros((n, H, W), np.float32)
    pdict = defaultdict(list)
    for i, (stem, imf, logf) in enumerate(pairs):
        imgs[i] = np.rot90(read_frame(imf, frame_shape), 1, axes=(0, 1))
        for lab, val in parse_poslog(logf).items():
            pdict[lab].append(val)
        if i % 250 == 0:
            print(f"  loaded {i}/{n}", flush=True)

    pos = {k: np.array([v[0] for v in pdict[k]], float)
           for k in ("xs", "xd", "ys", "zs", "yd", "zd") if k in pdict}
    xs_per = pos["xs"]
    fmean = imgs.mean(axis=(1, 2))
    fstd = imgs.std(axis=(1, 2))
    is_flat = fstd < std_thr  # smooth frame == open beam
    print(f"\nframe spatial std: flats {fstd[is_flat].min():.0f}..{fstd[is_flat].max():.0f}   "
          f"samples {fstd[~is_flat].min():.0f}..{fstd[~is_flat].max():.0f}   (STD_THR={std_thr:g})")
    print(f"flats={int(is_flat.sum())}  samples={int((~is_flat).sum())}")

    # ---- dead / hot pixels, measured on the flats --------------------------------------
    F = imgs[is_flat]
    pmed = np.median(F, axis=0)
    gmed = float(np.median(pmed))
    dead = ((pmed < dead_lo * gmed) | (pmed > dead_hi * gmed) | (F == 0).any(0)).astype(np.uint8)
    print(f"flat median = {gmed:.0f} counts   dead/hot pixels = {int(dead.sum())} "
          f"({100 * dead.mean():.3f}%)")
    if dead.mean() > dead_max_frac:
        raise ValueError(f"dead mask covers {100 * dead.mean():.1f}% of the detector. "
                         "Check dead_lo / dead_hi before inpainting anything.")

    # ---- split each xs block into projections + per-position flat grid ------------------
    scans_by_xs, grid_by_xs, centre_by_xs = OrderedDict(), OrderedDict(), OrderedDict()
    for xs in sorted(set(xs_per)):
        s_idx = np.where((xs_per == xs) & (~is_flat))[0]  # acquisition order = grid order
        f_idx = np.where((xs_per == xs) & (is_flat))[0]
        ns, nf = len(s_idx), len(f_idx)
        scans_by_xs[xs] = np.moveaxis(imgs[s_idx], 0, 2)  # RAW samples

        if nf == ns + 2:  # [pre, grid, post]
            g_idx = f_idx[1:-1]
        elif nf == 2:  # centre flats only
            g_idx = np.empty(0, int)
        else:
            raise ValueError(f"xs={xs:g}: {ns} projections but {nf} flats; expected "
                             f"{ns + 2} (with grid) or 2 (centre only).")

        centre_by_xs[xs] = dict(pre=float(imgs[f_idx[0]].mean()),
                                post=float(imgs[f_idx[-1]].mean()))

        if g_idx.size:
            # HARD CHECK: each grid flat must sit at its projection's detector position.
            dyd = float(np.abs(pos["yd"][s_idx] - pos["yd"][g_idx]).max())
            dzd = float(np.abs(pos["zd"][s_idx] - pos["zd"][g_idx]).max())
            if max(dyd, dzd) > 1e-6:
                raise ValueError(f"xs={xs:g}: flat/projection detector mismatch "
                                 f"max|dyd|={dyd:.3f} max|dzd|={dzd:.3f} mm. Pairing is wrong.")
            dzs = float(np.median(pos["zs"][s_idx] - pos["zs"][g_idx]))
            grid_by_xs[xs] = np.moveaxis(
                np.stack([inpaint_image(imgs[i], dead) for i in g_idx]), 0, 2)
            print(f"  xs={xs:g}: {ns} projections, {g_idx.size} per-position flats, "
                  f"(yd,zd) match exact, sample dropped {dzs:+.2f} mm in zs for the flats")
        else:
            print(f"  xs={xs:g}: {ns} projections, no per-position grid ({nf} centre flats)")

    # ---- share the grid across planes that do not have one ------------------------------
    if not grid_by_xs:
        raise ValueError("no per-position flat grid anywhere in this dataset; "
                         "per-projection flat-fielding is not possible.")
    if flat_donor is None:
        flat_donor = sorted(grid_by_xs)[0]
    elif flat_donor not in grid_by_xs:
        raise ValueError(f"flat_donor={flat_donor} has no grid; available: {sorted(grid_by_xs)}")

    def _ref(x):
        c = centre_by_xs[x]
        key = "post" if drift_ref == "openbeam" else drift_ref
        return c[key] if key in ("pre", "post") else 0.5 * (c["pre"] + c["post"])

    def _openbeam_peak(scans, ff, step=21):
        """Where this plane's UNOBSTRUCTED pixels land in projection/flat (mode of the
        ratio histogram around 1). Returns the extra factor the flats need."""
        pk = []
        for k in range(0, scans.shape[2], step):
            r = inpaint_image(scans[:, :, k], dead) / np.maximum(ff[:, :, k], 1.0)
            sel = r[(r > 0.85) & (r < 1.15)]
            if sel.size < 0.05 * r.size:
                continue
            h, e = np.histogram(sel, bins=200, range=(0.85, 1.15))
            pk.append(0.5 * (e[h.argmax()] + e[h.argmax() + 1]))
        return float(np.median(pk)) if pk else 1.0

    flats_by_xs = OrderedDict()
    print(f"\nflat grid donor: xs={flat_donor:g}   drift reference: '{drift_ref}' centre flat"
          f"   rescale: {drift_rescale}")
    openbeam_by_xs = OrderedDict()
    for xs in scans_by_xs:
        if xs in grid_by_xs:
            g, src, scale = grid_by_xs[xs], xs, 1.0
        else:
            g, src = grid_by_xs[flat_donor], flat_donor
            scale = _ref(xs) / _ref(flat_donor) if drift_rescale else 1.0
        # share the array when the scale is exactly 1 so we do not copy ~115 MB per plane
        ff = g if abs(scale - 1.0) < 1e-9 else (g * scale).astype(np.float32)
        ob = 1.0
        if drift_ref == "openbeam":
            ob = _openbeam_peak(scans_by_xs[xs], ff)
            if abs(ob - 1.0) > 1e-9:
                ff = (ff * ob).astype(np.float32)
        openbeam_by_xs[xs] = ob
        flats_by_xs[xs] = ff
        if flats_by_xs[xs].shape[2] != scans_by_xs[xs].shape[2]:
            raise ValueError(f"xs={xs:g}: {scans_by_xs[xs].shape[2]} projections vs "
                             f"{flats_by_xs[xs].shape[2]} flats.")
        print(f"  xs={xs:g}: grid from xs={src:g}, drift scale={scale:.4f} "
              f"({100 * (scale - 1):+.2f}%)" +
              (f", open-beam refine={ob:.4f} ({100 * (ob - 1):+.2f}%)" if drift_ref == "openbeam" else "") +
              f", centre pre/post = "
              f"{centre_by_xs[xs]['pre']:.0f}/{centre_by_xs[xs]['post']:.0f} counts")

    diag = dict(frame_mean=fmean, frame_std=fstd, is_flat=is_flat, xs_per=xs_per, pos=pos,
                std_thr=std_thr, dead_frac=float(dead.mean()), flat_median=gmed,
                ex_flat=imgs[np.where(is_flat)[0][:4]].copy(),
                ex_sample=imgs[np.where(~is_flat)[0][:4]].copy(),
                flat_order_mean=fmean[is_flat], flat_order_xs=xs_per[is_flat],
                centre_by_xs=centre_by_xs, flat_donor=flat_donor,
                grid_planes=sorted(grid_by_xs), drift_ref=drift_ref,
                openbeam_by_xs=openbeam_by_xs)
    return PlenopticData(scans_by_xs, flats_by_xs, dead, sorted(scans_by_xs), diag)
