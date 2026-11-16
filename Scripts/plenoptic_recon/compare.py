"""Compare two reconstructed volumes on the interior (crop voxels removed from every face)."""
from __future__ import annotations

import numpy as np


def load_volume(path):
    """Load a volume as a float64 numpy array from .npy, a raw torch tensor, or a .pt dict
    holding {"tensor": ..., "metadata": ...}."""
    path = str(path)
    if path.endswith(".npy"):
        return np.load(path).astype(np.float64)
    import torch

    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        obj = obj["tensor"]
    return obj.detach().cpu().numpy().astype(np.float64)


def compare(a, b, crop=50):
    """corr, rel_l2 (||a-b|| / ||b||), max_abs, mean_a, mean_b on the interior crop."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    if crop:
        sl = tuple(slice(crop, -crop) for _ in a.shape)
        a, b = a[sl], b[sl]
    fa, fb = a.ravel(), b.ravel()
    d = fa - fb
    nb = float(np.linalg.norm(fb))
    corr = float(np.corrcoef(fa, fb)[0, 1]) if fa.std() > 0 and fb.std() > 0 else float("nan")
    return dict(corr=corr, rel_l2=float(np.linalg.norm(d)) / nb if nb > 0 else float("nan"),
                max_abs=float(np.abs(d).max()), mean_a=float(fa.mean()), mean_b=float(fb.mean()))
