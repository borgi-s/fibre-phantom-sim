# Beamtime exp1 scripts (run 1: 261008, run 2: 261012)

Analysis and reconstruction scripts for the two 2x2-tile plenoptic scans of a glass-fibre cube
(21 x 21 grid per tile, 256 x 256 detector). `run1_261008/` and `run2_261012/` are as used for each
run; the two folders differ only in the run-specific constants and the extra steps listed below.
Large outputs (`*.npy`, `*.npz`, figures) are not stored in the repository.

All scripts take their input and output directories on the command line (no hard-coded data paths).
Recon scripts import `phantom_sim` (run with `Scripts/` on `PYTHONPATH`).

## Run order

`D` = directory of the indexed `.npy` stacks written by step 1; `ROOT` = raw data folder.

1. `01_load_raw_to_npy.py ROOT D` : raw images to `flats.npy`, `proj_*.npy`, `cflats.npy`, `meta.json`.
2. `prep_motors.py D` : per-image motor positions to `motors.npz`.
3. `02_quality_checks.py D` : completeness, timing, drift, flats, exposure linearity; writes `badpix.npy`.
4. `12_find_bad_pixels.py D` : adds pixels that fail only with the sample in; writes `badpix_proj.npy`.
5. Run 2 only: `16_flat_row0_check.py D`, then `17_fix_flat_row0.py D2 D1`
   (replaces the first flat row of run 2 using run 1; keeps `flats_orig.npy`).
6. `03_tile_registration.py D F` : tile-to-tile offsets (used for the mosaic offsets in step 7).
7. `07_refocus_stacks.py D OUT EXP` : shift-and-add refocus stacks and mosaic; gives the cube depth range
   used for the support in step 9.
8. `recon261008.py --data D --out R --run pass1 --wz 5e6 --n-iter 5` : pass 1 (no support), writes the
   outline `R/pass1/support.npz`. (Run 2 also passes the run 2 options below.)
9. `make_support_zr.py R/pass1/support.npz R/support_sdd1124.npz 1124.46 650 2.0 -66.0 [FRONT BACK]` :
   restricts the support to the refocus depth (run 1 defaults -564 / +432 um; run 2 passes its own).
10. `recon261008.py ... --support R/support_sdd1124.npz --wz 5e6 --n-iter 250 --badpix badpix_proj.npy
    [--save-full]` : pass 2 (final volume). Run 2 adds `--ys-c 0.70 --cflat-json D/cflat.json`.

`run261008.sh` (run 1, stages A to D) and `run261012.sh` (run 2, stages P/A/B/ALL) drive the sweeps
on the DTU HPC V100 queue (4 shared cards); they contain cluster paths and are meant to be edited.

Figure and comparison scripts (not needed for the recon): `04` fibre direction, `05` fibre tilt,
`06` rotation sketch, `08` 3D tracks, `09` cube slices, `10` recon slices, `11` compare runs,
`13` exposure vs 30 s, `14` 3D recon figures, `15` detector pattern; run 2 adds `18_compare_run1_run2.py`
and `fig_setup_sketch.py`.

## Dependencies

- `phantom_sim.fastrecon` (CG solver, monitor, noise estimate) and `phantom_sim.run_real_sweep.auto_support`
- `phantom_sim.geometry.XrayOperator`
- torch (CUDA) and ASTRA toolbox; developed and run on NVIDIA V100 GPUs
- numpy, scipy, matplotlib

## Known constants

| Constant | Run 1 | Run 2 |
|---|---|---|
| `YS_C` (commanded cube-centre ys, mm) | 0.85 | 0.70 (`--ys-c 0.70`) |
| `ZS_C` (mm) | -3.7 | -3.7 |
| magnification M | 22.8 | 22.8 |
| SDD (mm) | 1124.46 | 1124.46 |

- Tile origins in the mosaic (`OFF` in `07_refocus_stacks.py`) differ for tile 3 between the runs
  (run 2 registration).
- `cflat.json` (centre-flat medians per tile and for the flats-done image, keys `flatsdone`, `1`..`4`) is
  written by hand from the `cflat` entry of the `02_quality_checks.py` output (`qc.json`); no script writes it.
- Bad-pixel clusters (up to 7 pixels) are repaired by a fill from good neighbours, not a 3x3 median
  (the median left clipped values that focused into bright dots).
