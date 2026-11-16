"""Write the round-2 zoo queue items (2026-10-07 follow-up): <out>/smoke/*.json and <out>/full/*.json.

Round 1: only posref (free per-projection shifts) gave individual fibres, with void-like rims; its shift maps are
90-96% an affine ramp over the source grid per plane, changing with plane depth, and hit the 2 px cap in planes 2-3.
  B  posref shift models with a 6 px cap: free / poly0 / poly1 / poly2 / smoothed
  C  georef: per-plane depth (+ detector rotation) (+ poly1 / free shifts), from the fitted and the poslog depths
  A  gentle solvers (SIRT, OS-SART, L1-tvz, short CGLS) on the data corrected by round-1 posref__med

usage: python make_round2_queue.py <out dir>
"""
import json
import sys
from pathlib import Path

POSLOG_E = [0.0, 250.0, 500.0, 750.0]
CORR = "posref/posref__med"

FULL = [
    ("10", "posref", "r2-poly1-cap6", {"shift_model": "poly1", "max_shift_px": 6.0}, {"save_volume": True}),
    ("11", "posref", "r2-free-cap6", {"max_shift_px": 6.0}, {}),
    ("12", "posref", "r2-poly2-cap6", {"shift_model": "poly2", "max_shift_px": 6.0}, {}),
    ("13", "posref", "r2-smooth2-cap6", {"smooth_sigma": 2.0, "max_shift_px": 6.0}, {}),
    ("14", "posref", "r2-poly0-cap6", {"shift_model": "poly0", "max_shift_px": 6.0}, {}),
    ("20", "georef", "r2-depth", {"refine_rot": False}, {}),
    ("21", "georef", "r2-depth-poslog", {"refine_rot": False, "e_start": POSLOG_E}, {}),
    ("22", "georef", "r2-depth-rot", {}, {}),
    ("23", "georef", "r2-depth-rot-poly1", {"shift_model": "poly1", "max_shift_px": 6.0}, {"save_volume": True}),
    ("24", "georef", "r2-depth-rot-free", {"shift_model": "free", "max_shift_px": 6.0}, {}),
    ("25", "georef", "r2-alldepth-rot-poly1", {"fix_plane0": False, "shift_model": "poly1", "max_shift_px": 6.0},
     {}),
    ("30", "sirt", "r2-corr-posref-n50", {"n_iter": 50}, {"correct_from": CORR}),
    ("31", "sirt", "r2-corr-posref-n150", {"n_iter": 150}, {"correct_from": CORR}),
    ("32", "os_sart", "r2-corr-posref-e5", {"n_subsets": 16, "n_epochs": 5}, {"correct_from": CORR}),
    ("33", "os_sart", "r2-corr-posref-e15", {"n_subsets": 16, "n_epochs": 15}, {"correct_from": CORR}),
    ("34", "fista_l1tvz", "r2-corr-posref-med", {}, {"correct_from": CORR}),
    ("35", "fista_l1tvz", "r2-corr-posref-wzhi", {"wz": 200.0}, {"correct_from": CORR}),
    ("36", "cgls_support", "r2-corr-posref-n10", {"n_iter": 10}, {"correct_from": CORR}),
]

SMOKE = [
    ("00", "georef", "r2s-depth-rot-poly1", {"shift_model": "poly1", "max_shift_px": 6.0}, {}),
    ("01", "posref", "r2s-poly1", {"shift_model": "poly1", "max_shift_px": 6.0}, {}),
    ("02", "sirt", "r2s-corr", {}, {"correct_from": CORR}),
]


def write(out, items, smoke):
    out.mkdir(parents=True, exist_ok=True)
    for pre, meth, tag, params, extra in items:
        item = {"name": f"{meth}__{tag}", "method": meth, "params": params, **extra}
        if smoke:
            item["smoke"] = True
        (out / f"{pre}_{meth}__{tag}.json").write_text(json.dumps(item, indent=1), encoding="utf-8")
    print(out, len(items))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    write(root / "smoke", SMOKE, True)
    write(root / "full", FULL, False)
