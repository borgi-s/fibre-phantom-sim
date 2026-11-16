"""Command line: python -m plenoptic_recon {run,compare,info} ..."""
from __future__ import annotations

import argparse
import json
import sys

import plenoptic_recon  # noqa: F401  (imports scipy before torch)


def _build_parser():
    p = argparse.ArgumentParser(prog="plenoptic_recon")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a recipe (needs CUDA + astra)")
    r.add_argument("--recipe", required=True)
    r.add_argument("--planes", type=int, nargs="+", help="plane indices (0-based), overrides the recipe")
    r.add_argument("--n-iter", type=int, help="override solver.n_iter")
    r.add_argument("--out", help="output directory (default: recipe output.dir)")
    r.add_argument("--data-root", help="override data.root")
    r.add_argument("--name", help="output base name (default: recipe name, Zpos tag follows --planes)")

    c = sub.add_parser("compare", help="compare two volumes (.pt dict, raw tensor, or .npy)")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--crop", type=int, default=50)

    i = sub.add_parser("info", help="print the resolved recipe and geometry (no GPU)")
    i.add_argument("--recipe", required=True)
    return p


def _apply_overrides(cfg, args):
    from .recipe import plane_name

    if getattr(args, "planes", None):
        cfg["planes"] = list(args.planes)
        if not getattr(args, "name", None):
            cfg["name"] = plane_name(cfg["name"], cfg["planes"])
    if getattr(args, "n_iter", None) is not None:
        cfg["solver"]["n_iter"] = args.n_iter
    if getattr(args, "data_root", None):
        cfg["data"]["root"] = args.data_root
    return cfg


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.cmd == "compare":
        from .compare import compare, load_volume

        print(json.dumps(compare(load_volume(args.a), load_volume(args.b), crop=args.crop), indent=1))
        return 0

    from .recipe import load_recipe

    cfg = _apply_overrides(load_recipe(args.recipe), args)
    if args.cmd == "info":
        from .pipeline import info

        info(cfg)
        return 0

    from .pipeline import run

    run(cfg, out_dir=args.out, name=args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
