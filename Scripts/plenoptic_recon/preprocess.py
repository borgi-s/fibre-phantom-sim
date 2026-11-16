"""Per-projection flat-fielding and -log (port of notebook cell 20).

One flat per projection, matched on (yd,zd) by the loader. Clamped from below only, so
I/I0 > 1 stays negative instead of being forced to 0. No "push the background to zero" step.
"""
from __future__ import annotations

import numpy as np

from .advacam_io import inpaint_image


def preprocess(scans_by_xs, flats_by_xs, dead, cor=0):
    """Return (processed_by_xs, clip_stats).

    processed_by_xs: xs -> float32 CPU tensor of shape (rows, n_proj, cols).
    clip_stats: xs -> percent of pixels with ratio >= 1.
    """
    import torch

    processed, clip_stats = {}, {}
    for xs_val, scans in scans_by_xs.items():
        print(f"Processing xs = {xs_val}")
        projections = scans
        ff = flats_by_xs[xs_val]  # (H,W,N_PROJ), matched per projection
        if ff.shape[2] != projections.shape[2]:
            raise ValueError(f"xs={xs_val}: {projections.shape[2]} projections vs "
                             f"{ff.shape[2]} flats; counts must match.")

        pc = np.zeros_like(projections, dtype=np.float32)
        n_above_one = n_total = 0
        for n1 in range(projections.shape[-1]):
            ratio = inpaint_image(projections[:, :, n1], dead) / np.maximum(ff[:, :, n1], 1.0)
            n_above_one += int((ratio >= 1.0).sum())
            n_total += ratio.size
            pc[:, :, n1] = -np.log(np.clip(ratio, 1e-3, None))

        clip_stats[xs_val] = 100.0 * n_above_one / n_total
        print(f"  ratio >= 1 fraction: {clip_stats[xs_val]:.2f}%   "
              f"min/median/max corrected: {pc.min():.3e} / {np.median(pc):.3e} / {pc.max():.3e}")

        t = torch.tensor(pc.transpose(0, 2, 1), dtype=torch.float32)
        processed[xs_val] = torch.roll(t, cor, 2).contiguous()
    return processed, clip_stats
