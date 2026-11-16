"""Tiny fake Advacam dataset: 2 xs planes, 3x3 grid, 16x16 frames."""
from __future__ import annotations

import os

import numpy as np

SHAPE = (16, 16)
DEAD_PIX = (3, 4)  # (row, col) in the raw (pre-rot90) frame
N = 3
NPROJ = N * N
FLAT_LEVEL = 12000.0
HEADER = 15


def _grid(k):
    """Detector position of grid index k: yd is the fast axis, zd the slow one."""
    return (k % N - 1) * 19.0, (k // N - 1) * 19.0


def _write_frame(path, arr):
    np.savetxt(path, np.round(arr).astype(int), fmt="%d")


def _write_poslog(path, xs, ys, zs, yd, zd):
    with open(path, "w") as f:
        for i in range(HEADER):
            f.write(f"# header line {i}\n")
        for lab, v in (("xs", xs), ("xd", 1170.0), ("ys", ys), ("zs", zs), ("yd", yd), ("zd", zd),
                       ("tzs", 0.0), ("s1vg", 0.0)):
            f.write(f"{lab} {v} 0.0 0.0\n")


def make_fake_dataset(root, shuffle_flats=False, seed=0):
    """Write the dataset into `root` and return (img_dir, expected dict).

    Plane xs=130:   [pre, 9 proj, 9 flats, post]   (centre flats 12100 / 12000)
    Plane xs=130.5: [pre, 9 proj, post]            (centre flats 12700 / 12600)
    shuffle_flats reverses the grid positions recorded in the flat poslogs, which breaks the
    (yd,zd) pairing the loader must refuse.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    counter = [0]

    def emit(xs, kind, level, k=0, grid_k=None):
        stem = f"Image_26_{counter[0]:06d}"
        counter[0] += 1
        gk = k if grid_k is None else grid_k
        yd, zd = _grid(gk) if kind in ("proj", "grid") else (0.0, 0.0)
        ys, zs = -yd * 0.1, -zd * 0.1
        if kind == "grid":
            zs -= 5.0  # sample dropped 5 mm in zs for the flats
        if kind == "proj":
            frame = rng.uniform(1000.0, 12000.0, SHAPE)  # high spatial std
        else:
            frame = level + rng.normal(0.0, 40.0, SHAPE)  # smooth open beam
            frame[DEAD_PIX] = 0.0
        _write_frame(os.path.join(root, stem + "_Event.txt"), frame)
        _write_poslog(os.path.join(root, stem + ".poslog"), xs, ys, zs, yd, zd)

    emit(130.0, "centre", 12100.0)
    for k in range(NPROJ):
        emit(130.0, "proj", 0.0, k)
    for k in range(NPROJ):
        emit(130.0, "grid", FLAT_LEVEL, k, grid_k=(NPROJ - 1 - k) if shuffle_flats else k)
    emit(130.0, "centre", 12000.0)

    emit(130.5, "centre", 12700.0)
    for k in range(NPROJ):
        emit(130.5, "proj", 0.0, k)
    emit(130.5, "centre", 12600.0)
    return root, dict(drift_scale=12600.0 / 12000.0, dead_raw=DEAD_PIX, nproj=NPROJ)
