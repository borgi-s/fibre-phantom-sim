"""YAML recipe loading with defaults (requires PyYAML)."""
from __future__ import annotations

import copy
import os

RECIPES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recipes")

# Defaults are the published 260703 values; a recipe only needs to state what differs.
DEFAULTS = {
    "name": "plenoptic_recon",
    "description": "glass fibre cube in resin, 260703 plenoptic scan",
    "data": {
        "root": "/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/raw_data_extern/Plenoptics_geometryfixed",
        "dataset": "260703_plenoptics_glassfiber",
        "pattern": "Image_26_*_Event.txt",
        "img_dir_override": None,
    },
    "flats": {"std_thr": 1000.0, "dead_lo": 0.25, "dead_hi": 4.0, "dead_max_frac": 0.05,
              "donor": None, "drift_rescale": True, "drift_ref": "post"},
    "geometry": {
        "recon_pixel_size_um": 2.0, "grid_n": 21, "geom_from_poslog": False,
        "source_range_mm": 22.0, "det_range_mm": 177.4,
        "sod_mm": 129.24, "sdd_mm": 1171.57, "det_pixel_um": 55.0,
        "det_shape": [256, 256], "det_shape_oversampled": [356, 356],
        "vol_shape": [800, 650, 650], "vol_z_offset_pix": 200,
        "extra_z_distance_voxels": [141, 306, 503],
        "super_sampling": 2, "cor": 0, "do_oversampling": True,
    },
    "solver": {
        "kind": "adam_paper", "lr": 2.0e-4, "shifts_lr": 5.0e-6, "n_iter": 200,
        "tvz": 5.0e3, "tvy": 0.0, "tvx": 0.0, "clamp": [-1.0e-5, 100.0],
        "mbp_alpha": 5.0e-10, "mbp_start": 500,
        "mbp_centers": [3.5e-4, 4.78e-4, 6.2e-4], "mbp_width": 2.5e-5,
        "scheduler": {"factor": 0.5, "patience": 5, "threshold": 1.0e-6, "cooldown": 5},
        # cg solver only (newer recipe, not used in the paper)
        "wz": 5.0e3, "support": None,
    },
    "planes": [0],
    "output": {"dir": ".", "save_npy": False},
    "reference": None,
}


def deep_update(base, new):
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _coerce_numbers(cfg, ref):
    """PyYAML reads `5.0e3` (no exponent sign) as a string; turn such values back into numbers
    wherever the default is numeric."""
    for k, v in list(cfg.items()):
        r = ref.get(k)
        if isinstance(v, dict) and isinstance(r, dict):
            _coerce_numbers(v, r)
        elif isinstance(v, str) and isinstance(r, (int, float)) and not isinstance(r, bool):
            cfg[k] = float(v)
    return cfg


def load_recipe(path):
    """Load a recipe YAML (a bare name resolves inside the packaged recipes/ folder)."""
    try:
        import yaml
    except ImportError as e:  # pragma: no cover
        raise ImportError("PyYAML is required to read recipes: pip install pyyaml") from e
    if not os.path.isfile(path):
        for cand in (os.path.join(RECIPES_DIR, path), os.path.join(RECIPES_DIR, path + ".yaml")):
            if os.path.isfile(cand):
                path = cand
                break
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    cfg = _coerce_numbers(deep_update(copy.deepcopy(DEFAULTS), user), DEFAULTS)
    cfg["_recipe_path"] = os.path.abspath(path)
    return cfg


def plane_name(name, planes):
    """Swap the Zpos tag of a recipe name for the plane set, e.g. Zpos1 -> Zpos1and2.

    The published names are ..._Zpos1_..., ..._Zpos1and2_..., so planes [0,1] gives Zpos1and2.
    """
    if "Zpos1" not in name:
        return name
    tag = "Zpos" + "and".join(str(p + 1) for p in planes)
    return name.replace("Zpos1", tag, 1)
