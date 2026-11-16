"""Adam + position refinement solver exactly as published (notebook cells 60, 70, 72, 75).

One optimizer step PER PLANE per iteration (the notebook loop), then a clamp and one
scheduler step on the loss averaged over planes. The multibang penalty is implemented but
gated by mbp_start (500) so it never switches on in a 200-iteration run, as published.
"""
from __future__ import annotations

import time

from ..refine import position_refinement


def multibang_penalty(x_in, peakwidth, centers):
    """Cell 70. Pulls values toward the discrete levels in `centers` (fibre, matrix, ...)."""
    import torch

    B1 = peakwidth
    C1, C2, C3 = centers[0], centers[1], centers[2]
    return torch.clamp(1 - torch.exp(-((x_in - C1) / (2 * B1)) ** 2)
                       - torch.exp(-((x_in - C2) / (2 * B1)) ** 2)
                       - torch.exp(-((x_in - C3) / (2 * B1)) ** 2), 0, 1)


def make_cube_mask(vol_shape, device=None):
    """Cell 60: 1 inside a cube inset 50 voxels from every face, 0 outside."""
    import torch

    m = torch.zeros(tuple(vol_shape), device=device)
    m[50:-50, 50:-50, 50:-50] = 1
    return m


def _mem_mb():
    import torch

    return torch.cuda.memory_allocated() // (1024 * 1024) if torch.cuda.is_available() else 0


def run_adam_paper(A_ops, A_ops_OS, projections, planes, solver_cfg, vol_shape,
                   do_oversampling=True, device=None, projection_fn=None, log=print):
    """Run the published reconstruction.

    A_ops / A_ops_OS: per-plane operators (index = plane index in the sorted xs list).
    projections: per-plane sinogram tensors (rows, n_proj, cols) indexed by plane; entries for
    planes that are not reconstructed may be None (the shift arrays still span every plane).
    planes: plane indices to reconstruct. solver_cfg: the recipe's `solver` dict.
    Returns dict(x, shifts_vert, shifts_hor, history, best_loss).
    """
    import torch

    if projection_fn is None:
        from phantom_sim.geometry import make_projection_fn

        projection_fn = make_projection_fn()
    Projection = projection_fn
    s = solver_cfg
    n_iter = int(s["n_iter"])
    tvz_alpha, tvy_alpha, tvx_alpha = float(s["tvz"]), float(s["tvy"]), float(s["tvx"])
    mbp_alpha, mbp_start = float(s["mbp_alpha"]), int(s["mbp_start"])
    lo, hi = float(s["clamp"][0]), float(s["clamp"][1])
    gauss_centers = torch.tensor([float(c) for c in s["mbp_centers"]], device=device)
    gauss_thickness = float(s["mbp_width"])

    x = torch.nn.Parameter(torch.zeros(tuple(vol_shape), device=device))
    n_planes_total = len(projections)
    sino_out_size = next(p for p in projections if p is not None).shape  # (256, n_proj, 256)
    n_proj = sino_out_size[1]
    shifts_vert = torch.nn.Parameter(torch.zeros(n_proj, n_planes_total, device=device))
    shifts_hor = torch.nn.Parameter(torch.zeros(n_proj, n_planes_total, device=device))
    optimizer = torch.optim.Adam([{"params": [x], "lr": float(s["lr"]), "weight_decay": 0},
                                  {"params": [shifts_vert], "lr": float(s["shifts_lr"]), "weight_decay": 0},
                                  {"params": [shifts_hor], "lr": float(s["shifts_lr"]), "weight_decay": 0}])
    sch = s["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=float(sch["factor"]), patience=int(sch["patience"]),
        threshold=float(sch["threshold"]), cooldown=int(sch["cooldown"]))

    projections = [None if p is None else p.to(x.device) for p in projections]
    cube_mask = None
    best_loss = float("inf")
    hist = {k: [] for k in ("iter", "loss", "mbp", "tvz", "tvy", "tvx", "lr", "time")}

    for it in range(n_iter):
        start_time = time.time()
        position_losses = []
        for i, projections_tensor in enumerate(projections):
            if i not in planes:
                continue
            optimizer.zero_grad()

            if do_oversampling:
                out_oversample = Projection.apply(A_ops_OS[i], x)
                out = position_refinement(out_oversample, sino_out_size, shifts_vert[:, i], shifts_hor[:, i])
            else:
                out = Projection.apply(A_ops[i], x)

            if it < mbp_start:
                mbp = 0.0
            else:
                if cube_mask is None:
                    cube_mask = make_cube_mask(vol_shape, device=x.device)
                mbp = torch.mean(multibang_penalty(x[cube_mask.bool()], gauss_thickness, gauss_centers)
                                 * mbp_alpha)

            # A zero weight contributes exactly 0 to loss and gradient; skipping it avoids
            # building a volume-sized diff tensor for nothing.
            tvz = torch.mean(torch.abs(torch.diff(x, dim=0)) ** 2) * tvz_alpha if tvz_alpha else 0.0
            tvy = torch.mean(torch.abs(torch.diff(x, dim=1)) ** 2) * tvy_alpha if tvy_alpha else 0.0
            tvx = torch.mean(torch.abs(torch.diff(x, dim=2)) ** 2) * tvx_alpha if tvx_alpha else 0.0

            loss = torch.mean(torch.abs(out - projections_tensor) ** 2) + mbp + tvz + tvy + tvx
            loss.backward()
            optimizer.step()
            position_losses.append(loss.item())

        with torch.no_grad():
            x.data = torch.clamp(x.data, lo, hi)

        avg_loss = sum(position_losses) / len(position_losses)
        scheduler.step(avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss

        iter_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]
        for k, v in (("iter", it), ("loss", avg_loss), ("mbp", float(mbp)), ("tvz", float(tvz)),
                     ("tvy", float(tvy)), ("tvx", float(tvx)), ("lr", current_lr), ("time", iter_time)):
            hist[k].append(v)
        log(f"iter: {it}/{n_iter}, loss: {avg_loss:.3e}, mbp={mbp:.2e}, "
            f"tvz: {tvz:.2e}, tvy: {tvy:.2e}, tvx: {tvx:.2e}, LR: {current_lr:.2e}, "
            f"time: {iter_time:.2f}, mem: {_mem_mb()} MB")

    return dict(x=x.detach(), shifts_vert=shifts_vert.detach(), shifts_hor=shifts_hor.detach(),
                history=hist, best_loss=best_loss)
