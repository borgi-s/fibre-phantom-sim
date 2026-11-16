"""Core Imaging Library (CIL) backend for the plenoptic cone_vec geometry.

CIL's GPU projector for 3D cone beam IS ASTRA (cil.plugins.astra); since CIL 25 the
Cone3D_Flex acquisition geometry carries one source/detector pose per projection, which
the plugin maps 1:1 onto ASTRA's 12-column cone_vec rows:

    [src_xyz | det_centre_xyz | u * pixel_size_x | v * pixel_size_y]

So the forward/back projection cost per iteration is the same ASTRA kernel as
phantom_sim.geometry (minus our VoxelSuperSampling/DetectorSuperSampling=2, which the CIL
plugin does not set, i.e. it runs at super-sampling 1). Any speed-up therefore comes from
(a) the cheaper projector and (b) CIL's convergent algorithms (FISTA with a 1/L step,
CGLS, SIRT) replacing the hand-tuned Adam loop in phantom_sim.reconstruct.

Array conventions match phantom_sim.geometry exactly: volume (nz, ny, nx) with dim 0 the
beam axis on ASTRA Z, voxel size 1, beam-axis window shifted by vol_z_offset_pix;
projections in ASTRA order (det_rows, n_proj, det_cols). No transposes are needed.

No torch dependency: this module runs in a plain CIL + astra-toolbox conda env.
"""
import time

import numpy as np

from phantom_sim.reconstruct import new_history, update_history


def cone_vec_to_flex_args(vectors):
    """Split ASTRA cone_vec rows into Cone3D_Flex inputs.

    Returns (src_xyz, det_xyz, dir_x_unit, dir_y_unit, pixel_size_x, pixel_size_y).
    Cone3D_Flex takes unit detector directions plus one panel pixel size, so the
    per-projection |u| and |v| must be constant (true for build_plenoptic_geometry).
    """
    v = np.asarray(vectors, dtype=np.float64)
    u, w = v[:, 6:9], v[:, 9:12]
    pu = np.linalg.norm(u, axis=1)
    pv = np.linalg.norm(w, axis=1)
    if not (np.allclose(pu, pu[0]) and np.allclose(pv, pv[0])):
        raise ValueError("Cone3D_Flex needs one pixel size for all projections")
    return v[:, 0:3], v[:, 3:6], u / pu[:, None], w / pv[:, None], float(pu[0]), float(pv[0])


def make_cil_geometries(vol_shape, vectors, sinogram_size, vol_z_offset_pix=0):
    """Build (ImageGeometry, AcquisitionGeometry) equal to make_plenoptic_projector's.

    sinogram_size follows the driver convention [det_rows, det_cols, n_proj]. The
    acquisition labels are set to ASTRA order so the data array is (rows, n_proj, cols),
    identical to phantom_sim.geometry.XrayOperator output.
    """
    from cil.framework import AcquisitionGeometry, ImageGeometry

    nz, ny, nx = vol_shape
    rows, cols = int(sinogram_size[0]), int(sinogram_size[1])
    src, det, dx, dy, px, py = cone_vec_to_flex_args(vectors)
    ag = AcquisitionGeometry.create_Cone3D_Flex(
        source_position_set=src,
        detector_position_set=det,
        detector_direction_x_set=dx,
        detector_direction_y_set=dy,
        volume_centre_position=[0.0, 0.0, float(vol_z_offset_pix)],
    ).set_panel(num_pixels=[cols, rows], pixel_size=[px, py], origin="bottom-left")
    ag.dimension_labels = ("vertical", "projection", "horizontal")
    ig = ImageGeometry(voxel_num_x=nx, voxel_num_y=ny, voxel_num_z=nz,
                       voxel_size_x=1.0, voxel_size_y=1.0, voxel_size_z=1.0)
    return ig, ag


def make_cil_operator(ig, ag):
    """GPU ProjectionOperator (ASTRA cuda3d, super-sampling 1)."""
    from cil.plugins.astra.operators import ProjectionOperator
    return ProjectionOperator(ig, ag, device="gpu")


def _wrap(arr, geom):
    d = geom.allocate(None)
    d.fill(np.ascontiguousarray(arr, dtype=np.float32))
    return d


def reconstruct_cil(A, ig, ag, projections, method="fista", n_iter=200,
                    tv_weights=(0.0, 0.0, 0.0), mask=None, lower=0.0, upper=None,
                    x_init=None, log_every=10, metric_fn=None):
    """CIL counterpart of phantom_sim.reconstruct.reconstruct. Returns (recon, history).

    method="fista": minimises EXACTLY the Adam loop's objective,
        mean((m*(Ax-b))**2) + wz*mean(Dz x**2) + wy*mean(Dy x**2) + wx*mean(Dx x**2)
        subject to lower <= x <= upper,
    with the smooth part as a sum of weighted LeastSquares terms (no lr to tune: CIL sets
    the 1/L step from power-iteration operator norms) and the box as the proximal term.
    method="cgls": unconstrained, unregularised least squares (fast baseline).
    method="sirt": SIRT with the box constraint, unregularised.

    history uses the phantom_sim.reconstruct format; data_loss/tv_loss are logged only
    for fista (others log nan), metric_fn(recon numpy) goes into history["corr"].
    """
    from cil.optimisation.algorithms import CGLS, FISTA, SIRT
    from cil.optimisation.functions import IndicatorBox, LeastSquares
    from cil.optimisation.operators import FiniteDifferenceOperator

    b = _wrap(projections, ag)
    x0 = ig.allocate(0.0) if x_init is None else _wrap(x_init, ig)
    n_data = float(np.prod(b.shape))
    data_fn = None
    reg_fns = []

    if method == "fista":
        w = None if mask is None else _wrap(np.asarray(mask, dtype=np.float32) ** 2, ag)
        data_fn = LeastSquares(A, b, c=1.0 / n_data, weight=w)
        f = data_fn
        nz, ny, nx = ig.shape
        n_diff = {"vertical": (nz - 1) * ny * nx,
                  "horizontal_y": nz * (ny - 1) * nx,
                  "horizontal_x": nz * ny * (nx - 1)}
        zero = ig.allocate(0.0)
        for wgt, direction in zip(tv_weights, ("vertical", "horizontal_y", "horizontal_x")):
            if wgt:
                D = FiniteDifferenceOperator(ig, direction=direction, bnd_cond="Neumann")
                reg = LeastSquares(D, zero, c=float(wgt) / n_diff[direction])
                reg_fns.append(reg)
                f = f + reg
        g = IndicatorBox(lower=-np.inf if lower is None else lower,
                         upper=np.inf if upper is None else upper)
        algo = FISTA(initial=x0, f=f, g=g, update_objective_interval=10 ** 9)
    elif method == "cgls":
        # CIL >= 26: no tolerance kwarg (early stopping is a callback), so CGLS runs n_iter.
        algo = CGLS(initial=x0, operator=A, data=b, update_objective_interval=10 ** 9)
    elif method == "sirt":
        algo = SIRT(initial=x0, operator=A, data=b, lower=lower, upper=upper,
                    update_objective_interval=10 ** 9)
    else:
        raise ValueError(f"unknown method {method!r}")

    # history["time"] is pure solver time (includes FISTA's one-off operator-norm power
    # iteration on the first step), excluding the logging FP and metric below.
    history = new_history()
    t_el = 0.0
    done = 0
    while done < n_iter:
        step = 1 if done == 0 else min(log_every, n_iter - done)
        t0 = time.time()
        algo.run(step, callbacks=[])
        t_el += time.time() - t0
        done += step
        it = done - 1
        x_np = algo.solution.as_array()
        if data_fn is not None:
            dl = float(data_fn(algo.solution))
            tl = float(sum(r(algo.solution) for r in reg_fns))
        else:
            dl = tl = float("nan")
        corr = None if metric_fn is None else float(metric_fn(x_np))
        update_history(history, it, t_el, dl, tl, None, corr)
    return algo.solution.as_array().astype(np.float32), history
