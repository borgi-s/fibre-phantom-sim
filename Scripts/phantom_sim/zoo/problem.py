"""Shared real-data problem for the reconstruction zoo (260703 glass cube, four xs planes).

Build the cache once (CPU + a GPU for the support):
    python -m phantom_sim.zoo.problem --build --cache <dir> --ref <exp8 dose_f1_full.pt>
Then every method loads it in seconds with load_problem(cache).

Cache contents (per plane k = 0..3, sinogram layout (rows, n_proj, cols) = ASTRA order):
    sino_k.npy    -log(sample / flat), float32 (256, 441, 256)  [exactly run_plenoptic_dose.normalize_to_sinogram]
    counts_k.npy  inpainted raw sample counts, same layout (for statistical weights)
    flats_k.npy   matched flat counts, same layout
    support.npy   uint8 (800, 650, 650) auto support from the exp8 recon; meta.json has zr = (z0, z1)
Geometry: plane k = position 0 with the sample e_k voxels further from the source (E_VOX, fitted on the data
residual in exp13: 171, 336, 533 voxels; detector fixed).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import matplotlib  # before torch, as scipy below (CXXABI_1.3.15 on DTU HPC conda envs)

matplotlib.use("Agg")
import scipy.ndimage  # noqa: E402,F401

E_VOX = [0.0, 171.0, 336.0, 533.0]
VOL_SHAPE = (800, 650, 650)


def build_plane_projector(e_vox, super_sampling=1, n_det_rows=256, n_det_cols=256):
    """cone_vec projector of one plane (run_real_fastrecon.build_projector with the sample moved by e_vox)."""
    import phantom_sim.run_plenoptic_dose as d
    source_range = d.SOURCE_RANGE_MM_FIXED * 1e3 / d.recon_pixel_size
    det_range = d.DET_RANGE_MM_FIXED * 1e3 / d.recon_pixel_size
    n = d.GRID_N
    src = np.meshgrid(np.linspace(-source_range, source_range, n),
                      np.linspace(source_range, -source_range, n), indexing="ij")
    src = np.flip(np.stack([c.flatten() for c in src], axis=0), 0)
    det = np.meshgrid(np.linspace(det_range, -det_range, n),
                      np.linspace(-det_range, det_range, n), indexing="ij")
    det = np.flip(np.stack([c.flatten() for c in det], axis=0), 0)
    sod = d.z_voxels_downscale * 12.924e4 / d.recon_pixel_size + d.z_pos_offset
    sdd = d.z_voxels_downscale * 117.157e4 / d.recon_pixel_size - d.z_pos_offset
    pid, _ = d.setup_astra_plenoptic(
        vol_recon_size=d.CT_vol_size, src_vu_pix=src, det_vu_pix=det, vol_z0_pix=sod + e_vox, detector_z=sdd,
        pixel_size_x=d.pixel_size_x, pixel_size_y=d.pixel_size_y, sinogram_size=[n_det_rows, n_det_cols, det.shape[-1]],
        super_sampling=super_sampling, vol_z_offset_pix=d.vol_z_offset_pix)
    return pid


def rotate_detector(pid, rot_deg, ss=1):
    """New projector = pid with every detector rotated in its own plane by rot_deg about its centre (u, v vectors
    rotated about the beam axis z; source and detector centres unchanged). Deletes pid. rot_deg = 0 returns pid.
    One rotation parameter is all that is identifiable: a rotation of the scan grid relative to the pixel axes is
    the same as this rotation plus a rotation of the volume."""
    if not rot_deg:
        return pid
    import astra
    pg = astra.projector3d.projection_geometry(pid)
    vg = astra.projector3d.volume_geometry(pid)
    vec = np.array(pg["Vectors"], dtype=np.float64)
    c, s = np.cos(np.deg2rad(rot_deg)), np.sin(np.deg2rad(rot_deg))
    for j in (6, 9):  # u = cols 6:9, v = cols 9:12; rotate their (x, y) components
        x, y = vec[:, j].copy(), vec[:, j + 1].copy()
        vec[:, j], vec[:, j + 1] = c * x - s * y, s * x + c * y
    pg2 = astra.create_proj_geom("cone_vec", pg["DetectorRowCount"], pg["DetectorColCount"], vec)
    astra.projector3d.delete(pid)
    return astra.create_projector("cuda3d", pg2, vg, {"VoxelSuperSampling": ss, "DetectorSuperSampling": ss})


def plane_op(e_vox, rot_deg=0.0, ss=1):
    """XrayOperator of one plane: sample e_vox voxels further from the source, detectors rotated by rot_deg."""
    import phantom_sim.run_plenoptic_dose as d
    return d.XrayOperator(rotate_detector(build_plane_projector(e_vox, ss), rot_deg, ss))


def projection_subset(A, idx):
    """XrayOperator for a subset of one plane's projections (OS methods). idx: list of projection indices."""
    import astra
    import phantom_sim.run_plenoptic_dose as d
    pg = astra.projector3d.projection_geometry(A.projector_id)
    vg = astra.projector3d.volume_geometry(A.projector_id)
    vec = pg["Vectors"][np.asarray(idx)]
    pg2 = astra.create_proj_geom("cone_vec", pg["DetectorRowCount"], pg["DetectorColCount"], vec)
    opts = {"VoxelSuperSampling": 1, "DetectorSuperSampling": 1}
    return d.XrayOperator(astra.create_projector("cuda3d", pg2, vg, opts))


class StackOp:
    """Several plenoptic planes under one volume: sinograms concatenated along the projection axis (dim 1)."""

    def __init__(self, ops):
        self.ops = ops
        self.vol_shape = ops[0].vol_shape
        self.n = [int(A.proj_shape[1]) for A in ops]
        self.proj_shape = (ops[0].proj_shape[0], sum(self.n), ops[0].proj_shape[2])

    def __call__(self, x):
        import torch
        return self.ops[0](x) if len(self.ops) == 1 else torch.cat([A(x) for A in self.ops], dim=1)

    def T(self, y):
        if len(self.ops) == 1:
            return self.ops[0].T(y)
        out, i = None, 0
        for A, n in zip(self.ops, self.n):
            v = A.T(y[:, i:i + n].contiguous())
            out = v if out is None else out.add_(v)
            i += n
        return out

    def delete(self):
        import astra
        for A in self.ops:
            astra.projector3d.delete(A.projector_id)


class Problem:
    """Everything a method needs. All tensors on the GPU unless noted.

    A          StackOp over the selected planes (super-sampling ss), A(x) -> (256, sum n_proj, 256), A.T(y) -> volume
    b          stacked -log sinogram (GPU)
    planes     plane indices used; A.ops[i] is the XrayOperator of planes[i]
    support    float 0/1 volume (GPU); zr = (z0, z1) sample depth extent (z-penalty must not cross it)
    counts(), flats()  stacked raw counts / flats (GPU, loaded on demand, same layout as b)
    sigma2_est GT-free per-pixel noise variance of b
    e_vox, rot_deg  current per-plane depth offsets (voxels) and detector rotations (deg), one per entry of planes
    shifts     None or the (sum n_proj, 2) per-projection data shifts (rows, cols; px) already applied to b

    Geometry / data corrections from an earlier run (run_zoo item key "correct_from") are applied with
    apply_correction(info): e_vox / rot_deg rebuild the projectors, shift_dy_px / shift_dx_px resample b.
    """

    def __init__(self, cache, planes=(0, 1, 2, 3), ss=1, e_vox=None, rot_deg=None):
        import torch
        from phantom_sim.fastrecon import noise_var_estimate
        self.cache = Path(cache)
        self.planes = list(planes)
        self.ss = int(ss)
        self.meta = json.load(open(self.cache / "meta.json", encoding="utf-8"))
        self.zr = tuple(self.meta["zr"])
        self.e_vox = [float(E_VOX[k]) for k in self.planes] if e_vox is None else [float(v) for v in e_vox]
        self.rot_deg = [0.0] * len(self.planes) if rot_deg is None else [float(v) for v in rot_deg]
        self.A = StackOp([plane_op(e, r, self.ss) for e, r in zip(self.e_vox, self.rot_deg)])
        self.b = torch.cat([torch.from_numpy(np.load(self.cache / f"sino_{k}.npy")) for k in self.planes], 1).cuda()
        self.support = torch.from_numpy(np.load(self.cache / "support.npy")).cuda().float()
        self.sigma2_est, _ = noise_var_estimate(self.b)
        self.vol_shape = VOL_SHAPE
        self.shifts = None

    def set_plane(self, i, e_vox=None, rot_deg=None):
        """Rebuild the projector of planes[i] with a new depth offset and / or detector rotation."""
        import astra
        if e_vox is not None:
            self.e_vox[i] = float(e_vox)
        if rot_deg is not None:
            self.rot_deg[i] = float(rot_deg)
        astra.projector3d.delete(self.A.ops[i].projector_id)
        self.A.ops[i] = plane_op(self.e_vox[i], self.rot_deg[i], self.ss)

    def apply_correction(self, info):
        """Apply the geometry (e_vox, rot_deg) and data shifts (shift_dy_px, shift_dx_px) stored in a run's info."""
        import torch
        from phantom_sim.zoo.methods.posref import shift_images
        for i in range(len(self.planes)):
            e = info["e_vox"][i] if "e_vox" in info else None
            r = info["rot_deg"][i] if "rot_deg" in info else None
            if (e is not None and e != self.e_vox[i]) or (r is not None and r != self.rot_deg[i]):
                self.set_plane(i, e, r)
        if "shift_dy_px" in info:
            s = torch.tensor(np.stack([info["shift_dy_px"], info["shift_dx_px"]], 1), dtype=torch.float32,
                             device="cuda")
            if s.shape[0] != self.b.shape[1]:
                raise ValueError(f"correction has {s.shape[0]} shifts, data has {self.b.shape[1]} projections")
            self.b = shift_images(self.b, -s)  # same convention as posref: b_s(r) = b0(r + s)
            self.shifts = s

    def _stack(self, kind):
        import torch
        return torch.cat([torch.from_numpy(np.load(self.cache / f"{kind}_{k}.npy")) for k in self.planes], 1).cuda()

    def counts(self):
        return self._stack("counts")

    def flats(self):
        return self._stack("flats")


def build_cache(cache, ref_path):
    import torch
    import phantom_sim.run_plenoptic_dose as d
    from phantom_sim.run_real_fastrecon import load_pt_volume
    from phantom_sim.run_real_sweep import auto_support
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    img_dir = d._find_img_dir(d.DATA_ROOT, d.DATASET, d.PATTERN)
    log_dir = os.path.join(img_dir, "ADVACAM_LOG")
    if not os.path.isdir(log_dir):
        log_dir = img_dir
    scans, flats, dead, unique_xs, _, _ = d.load_plenoptic_with_flats(img_dir, log_dir, d.PATTERN)
    for k, xs in enumerate(unique_xs):
        np.save(cache / f"sino_{k}.npy", d.normalize_to_sinogram(scans[xs], flats[xs], dead).numpy())
        cnt = np.stack([d.inpaint_image(scans[xs][:, :, i], dead) for i in range(scans[xs].shape[2])], 2)
        for name, arr in (("counts", cnt), ("flats", flats[xs])):  # same transpose as normalize_to_sinogram
            np.save(cache / f"{name}_{k}.npy", np.ascontiguousarray(np.asarray(arr, np.float32).transpose(0, 2, 1)))
        print(f"plane {k} xs={xs:g} cached", flush=True)
    ref = torch.tensor(load_pt_volume(ref_path), device="cuda")
    sup, zr = auto_support(ref, thr=0.3, close=15, dil=5)
    np.save(cache / "support.npy", sup.cpu().numpy().astype(np.uint8))
    json.dump({"zr": list(zr), "e_vox": E_VOX, "planes": [float(x) for x in unique_xs], "ref": str(ref_path)},
              open(cache / "meta.json", "w", encoding="utf-8"), indent=1)
    print("CACHE DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    if a.build:
        build_cache(a.cache, a.ref)
