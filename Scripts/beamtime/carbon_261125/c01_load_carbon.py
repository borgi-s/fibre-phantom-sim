"""Load the carbon-rod plenoptic run (cf_run, started 2026-11-26) into indexed .npy stacks.

The carbon run differs from runs 261008 / 261012 / 261020 in three ways that break
`run2_261012/01_load_raw_to_npy.py`:
  1. Every image is written as 1 s frames (PLEN_FRAME_TIME 1, the Timepix3 Event counter
     is 10 bit and overflows above ~1.6 s at 3 keV): `<tag>_e120s_<date>_<NN>_Event.txt`,
     one file per frame, one poslog per image. This script sums the frames.
  2. A 120 s projection holds ~77k open-beam counts per pixel, above uint16, so stacks
     are stored as uint32.
  3. The run crashed and was restarted (Fri 2026-11-27), so the data may hold an
     incomplete first attempt next to the complete restart. For every grid position the
     NEWEST image is kept; `--after` drops everything acquired before a given time.

Reads a zip directly (no unzip needed; the unpacked run is ~150 GB of text) or a folder.
Only `*_Event.txt` frames are read; `*_iToT.txt` (14 bit, saturates, unused) is ignored.

Outputs (OUT dir), same names as 01_load_raw_to_npy.py + prep_motors.py + 02/12 so that
`run2_261012/recon261008.py` runs on them unchanged (with --exp 120 --flat-exp 60):
  flats.npy                 (21,21,256,256) uint32, [iz, iy] from (zd, yd) / 19 mm
  proj_Proj_T{t}_e{EE}.npy  (21,21,256,256) uint32
  cflats.npy, cflat_names.json   centre flats in time order
  cflat.json                centre-flat medians {flatsdone, 1..4} for --cflat-json
  motors.npz                T{t}_e{EE}_{ys,zs,yd,zd,xs,xd} and flat_{...}, (21,21)
  badpix.npy                flat-gain outliers (gain < 0.5 or > 1.5), as 02_quality_checks.py
  badpix_proj.npy           + pixels that fail only with the sample in, as 12_find_bad_pixels.py
  meta.json                 one record per image (tag, exp, date, frames, motors, dsc, kind)
  qc.json                   completeness, duplicates, timing, kV/uA, threshold, flat stats,
                            max counts per frame (10-bit saturation check), transmission
  others/                   any other images (alignment, tests), summed, with a json list

Usage (any env with numpy + scipy, e.g. pleno_v100_min on a CPU node):
    python c01_load_carbon.py <run zip or folder> <OUT> [--after yy_mm_dd_hh_mm_ss]
                              [--workers 8] [--allow-incomplete]
"""
import argparse
import json
import os
import re
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np

N = 256
GRID = 21
STEP_MM = 19.0
MOT = ("ys", "zs", "yd", "zd", "xs", "xd", "s1hg", "s1vg")
EVENT_RE = re.compile(r"^(?P<tag>.+?)_e(?P<exp>\d+)s_(?P<date>\d\d(?:_\d\d){5})(?:_(?P<fr>\d+))?_Event\.txt$")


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
    """{(tag, date): {'exp', 'frames': [names], 'dsc', 'poslog'}}"""
    imgs, poslogs = {}, {}
    for n in src.names():
        b = n.rsplit("/", 1)[-1]
        if b.endswith(".poslog"):
            poslogs[b[: -len(".poslog")]] = n
            continue
        m = EVENT_RE.match(b)
        if m:
            key = (m.group("tag"), m.group("date"))
            e = imgs.setdefault(key, {"exp": int(m.group("exp")), "frames": [], "dsc": None})
            e["frames"].append(n)
    names = set(src.names())
    for (tag, date), e in imgs.items():
        e["frames"].sort(key=lambda s: int(EVENT_RE.match(s.rsplit("/", 1)[-1]).group("fr") or 0))
        d = e["frames"][0] + ".dsc"
        e["dsc"] = d if d in names else None
        e["poslog"] = poslogs.get(f"{tag}_e{e['exp']:02d}s_{date}")
    return imgs


def parse_dsc(txt):
    out = {}
    for key, name in (("acq_time", "Acq time"), ("start_time", "Start time"), ("thr", "Threshold")):
        m = re.search(r'"' + name + r'" \(.*?\n.*?\n([0-9.eE+-]+)', txt)
        out[key] = float(m.group(1)) if m else None
    return out


def parse_poslog(txt):
    out = {}
    for line in txt.splitlines():
        s = line.split()
        if len(s) == 3 and s[0] in MOT:
            out[s[0]] = float(s[1])
        if line.startswith("Number counts"):
            out["ncount"] = int(line.split(":")[1])
        if line.startswith("Acquisition time"):
            out["frame_t"] = float(line.split(":")[1])
        if line.startswith("Source setpoint current"):
            out["uA"] = float(line.split(":")[1])
        if line.startswith("Source setpoint voltage"):
            out["kV"] = float(line.split(":")[1])
    return out


# ------------------------------------------------------------------ workers
_SRC = None


def _init(path):
    global _SRC
    _SRC = Source(path)


def _read(job):
    """Sum the frames of one image. Returns (key, summed uint32 image, max per frame, n frames)."""
    key, frames = job
    tot = np.zeros((N, N), np.int64)
    fmax = 0
    for n in frames:
        a = np.array(_SRC.text(n).split(), dtype=np.int64)
        if a.size != N * N:
            raise ValueError(f"{n}: {a.size} values, expected {N * N}")
        fmax = max(fmax, float(np.percentile(a, 99.9)))  # p99.9, not max: hot pixels sit at 1022
        tot += a.reshape(N, N)
    return key, tot.astype(np.uint32), fmax, len(frames)


# ------------------------------------------------------------------ main
def kind_of(tag):
    if tag == "Flat":
        return "flat"
    if tag.startswith("CFlat"):
        return "cflat"
    if re.fullmatch(r"Proj_T[1-4]", tag):
        return "proj"
    return "other"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="run zip or data folder")
    p.add_argument("out")
    p.add_argument("--after", default=None, help="ignore images with date < this (yy_mm_dd_hh_mm_ss), e.g. the restart time")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--allow-incomplete", action="store_true", help="write stacks even if grid positions are missing (zeros)")
    a = p.parse_args(argv)
    os.makedirs(os.path.join(a.out, "others"), exist_ok=True)

    t0 = time.time()
    src = Source(a.src)
    imgs = index_images(src)
    print(f"indexed {len(imgs)} images ({sum(len(e['frames']) for e in imgs.values())} frames) in {time.time() - t0:.0f} s", flush=True)
    if a.after:
        before = len(imgs)
        imgs = {k: v for k, v in imgs.items() if k[1] >= a.after}
        print(f"--after {a.after}: dropped {before - len(imgs)} images", flush=True)

    # metadata (poslog + dsc of frame 0) and grid slot for each image
    meta = {}
    for (tag, date), e in imgs.items():
        pos = parse_poslog(src.text(e["poslog"])) if e["poslog"] else {}
        dsc = parse_dsc(src.text(e["dsc"])) if e["dsc"] else {}
        rec = dict(tag=tag, exp=e["exp"], date=date, n_frames=len(e["frames"]), poslog=bool(e["poslog"]),
                   kind=kind_of(tag), **pos, **dsc)
        if rec["kind"] in ("flat", "proj"):
            if "yd" not in pos:
                raise SystemExit(f"no poslog for {tag} {date}: cannot place it on the grid")
            rec["iy"] = int(round(pos["yd"] / STEP_MM)) + GRID // 2
            rec["iz"] = int(round(pos["zd"] / STEP_MM)) + GRID // 2
        meta[(tag, date)] = rec

    # keep the newest image per grid slot (crash + restart leaves repeats)
    slots, dup = {}, {}
    for k in sorted(meta, key=lambda k: k[1]):
        r = meta[k]
        if r["kind"] not in ("flat", "proj"):
            continue
        s = (r["tag"], r["exp"], r["iz"], r["iy"])
        if s in slots:
            dup[f"{s[0]}_e{s[1]}"] = dup.get(f"{s[0]}_e{s[1]}", 0) + 1
            meta[slots[s]]["superseded"] = True
        slots[s] = k
    if dup:
        print("repeated grid positions (newest kept):", dup, flush=True)
    keep = [k for k in meta if not meta[k].get("superseded")]

    stacks, counts, fmax = {}, {}, {}
    cfl, cfl_names, others, other_recs = [], [], [], []
    jobs = [(k, imgs[k]["frames"]) for k in keep]
    with Pool(a.workers, initializer=_init, initargs=(a.src,)) as pool:
        for i, (k, img, mx, nf) in enumerate(pool.imap_unordered(_read, jobs, chunksize=4)):
            r = meta[k]
            r["p999_per_frame_max"] = mx
            fmax.setdefault(r["kind"], []).append(mx)
            if r["kind"] in ("flat", "proj"):
                sk = "flats" if r["kind"] == "flat" else f"proj_{r['tag']}_e{r['exp']:02d}"
                if sk not in stacks:
                    stacks[sk] = np.zeros((GRID, GRID, N, N), np.uint32)
                    counts[sk] = np.zeros((GRID, GRID), np.int32)
                stacks[sk][r["iz"], r["iy"]] = img
                counts[sk][r["iz"], r["iy"]] += 1
            elif r["kind"] == "cflat":
                cfl.append(img)
                cfl_names.append(f"{r['tag']}_{r['date']}")
            else:
                others.append(img)
                other_recs.append(r)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1} / {len(jobs)} images, {time.time() - t0:.0f} s", flush=True)

    qc = {"source": os.path.abspath(a.src), "after": a.after, "duplicates_dropped": dup, "missing": {}}
    for sk, c in counts.items():
        miss = int((c == 0).sum())
        qc["missing"][sk] = miss
        print(f"{sk}: {GRID * GRID - miss} / {GRID * GRID} positions", flush=True)
    if any(qc["missing"].values()) and not a.allow_incomplete:
        json.dump(qc, open(os.path.join(a.out, "qc.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("incomplete grid (see qc.json); rerun with --allow-incomplete to write the stacks anyway")
    for sk, v in stacks.items():
        np.save(os.path.join(a.out, sk + ".npy"), v)

    # centre flats in time order + cflat.json for recon261008.py --cflat-json
    order = np.argsort([n.split("_", 2)[-1] for n in cfl_names])
    cfl_names = [cfl_names[i] for i in order]
    c = slice(64, 192)
    cfl_arr = np.array(cfl)[order] if cfl else np.zeros((0, N, N), np.uint32)
    np.save(os.path.join(a.out, "cflats.npy"), cfl_arr)
    json.dump(cfl_names, open(os.path.join(a.out, "cflat_names.json"), "w", encoding="utf-8"))
    cmed = {n: float(np.median(x[c, c])) for n, x in zip(cfl_names, cfl_arr)}
    qc["cflat_median"] = cmed
    cj = {}
    for key, tag in (("flatsdone", "CFlat_flatsdone"), ("1", "CFlat_T1"), ("2", "CFlat_T2"), ("3", "CFlat_T3"), ("4", "CFlat_T4")):
        hits = [v for n, v in cmed.items() if n.startswith(tag + "_")]
        if hits:
            cj[key] = hits[-1]  # newest
    json.dump(cj, open(os.path.join(a.out, "cflat.json"), "w", encoding="utf-8"), indent=1)
    if len(cj) < 5:
        print("WARNING: cflat.json incomplete:", cj, "(centre-flat tags found:", sorted({n.rsplit('_', 6)[0] for n in cfl_names}), ")")

    # motors.npz as prep_motors.py
    mot = {}
    for k in keep:
        r = meta[k]
        if r["kind"] not in ("flat", "proj"):
            continue
        key = "flat" if r["kind"] == "flat" else f"{r['tag'].replace('Proj_', '')}_e{r['exp']:02d}"
        for m in ("ys", "zs", "yd", "zd", "xs", "xd"):
            mot.setdefault(f"{key}_{m}", np.full((GRID, GRID), np.nan))[r["iz"], r["iy"]] = r.get(m, np.nan)
    np.savez(os.path.join(a.out, "motors.npz"), **mot)

    # bad pixels: flat gain (02_quality_checks.py) + projection outliers (12_find_bad_pixels.py)
    if "flats" in stacks:
        from scipy import ndimage as ndi

        F = stacks["flats"].astype(np.float64)
        fmed = np.median(F[:, :, c, c], axis=(2, 3))
        gain = F.sum(axis=(0, 1)) / np.median(F.sum(axis=(0, 1)))
        dead = (gain < 0.5) | (gain > 1.5)
        np.save(os.path.join(a.out, "badpix.npy"), dead)
        qc["flat_median_min_max_mean"] = [float(fmed.min()), float(fmed.max()), float(fmed.mean())]
        qc["bad_pixels_flat"] = int(dead.sum())
        projs = sorted(k for k in stacks if k.startswith("proj_"))
        if projs:
            means, tr = [], {}
            Fc = np.clip(F, 1, None)
            for sk in projs:
                P = stacks[sk].astype(np.float64)
                A = -np.log(np.clip(P / Fc, 1e-3, None))  # exposure ratio is a constant offset, irrelevant here
                means.append(A.mean(axis=(0, 1)))
                e = int(sk.rsplit("_e", 1)[1])
                fexp = int(np.median([meta[k]["exp"] for k in keep if meta[k]["kind"] == "flat"]))
                T = np.median(P[:, :, c, c], axis=(2, 3)) / (fmed * e / fexp)
                tr[sk] = [float(np.median(T)), float(T.min()), float(T.max())]
            m = np.mean(means, axis=0)
            dev = m - ndi.median_filter(m, 5)
            s = 1.4826 * np.median(np.abs(dev[~dead]))
            new = (np.abs(dev) > 8 * s) & ~dead
            np.save(os.path.join(a.out, "badpix_proj.npy"), dead | new)
            qc["bad_pixels_proj_extra"] = int(new.sum())
            qc["transmission_centre_median_min_max"] = tr

    recs = [meta[k] for k in sorted(meta, key=lambda k: k[1])]
    st = [r["start_time"] for r in recs if r.get("start_time")]
    if st:
        qc["duration_h"] = (max(st) - min(st)) / 3600
    qc["kV_uA"] = sorted({(r.get("kV"), r.get("uA")) for r in recs}, key=str)
    qc["xs_xd"] = sorted({(r.get("xs"), r.get("xd")) for r in recs}, key=str)
    qc["threshold_keV"] = sorted({round(r.get("thr") or 0, 3) for r in recs})
    qc["frames_per_image"] = sorted({(r["kind"], r["exp"], r["n_frames"]) for r in recs if not r.get("superseded")}, key=str)
    qc["frame_p999_counts_median_max"] = {k: [float(np.median(v)), float(max(v))] for k, v in fmax.items()}
    qc["note_10bit"] = "Event counter saturates at 1023 per 1 s frame; per-frame p99.9 near 1023 means real saturation (test_003 open beam: ~740)"
    if others:
        np.save(os.path.join(a.out, "others", "others.npy"), np.array(others))
        json.dump(other_recs, open(os.path.join(a.out, "others", "others.json"), "w", encoding="utf-8"), indent=1)
    json.dump(recs, open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8"))
    json.dump(qc, open(os.path.join(a.out, "qc.json"), "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps({k: qc[k] for k in ("missing", "duplicates_dropped", "kV_uA", "threshold_keV", "frames_per_image") if k in qc}, default=str))
    print(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
