# Beamtime exp1 scripts (run 1: 261008, run 2: 261012, tilt run: 261020, run 3: 261113)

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

## 261020 (tilt run, tzs -7): `run3_261020/`

Same pipeline as run 2, scripts from `run2_261012/`; reconstructed 2026-11-16 in
`analysis/handoff_2026-11/work/261020/`.

1. `prep261020.bsub` (CPU): unzip the archive, steps 1 to 4, flat row 0 check.
2. `prep2_261020.bsub` (CPU): `cflat.json` (from `qc/qc.json`), flat row 0 rebuilt from run 1
   (same source transient as run 2), tile registration, refocus stacks for 261020 and run 2, and
   `refocus_sharpness.py` (sharpness vs depth).
3. Support depth: run 2 used FRONT -668 / BACK +288 um, i.e. the 0.9 crossings of its sharpness curve
   (-640 / +300) minus 28 / 12 um; the same rule on 261020 (crossings -513 / +462) gives -541 / +450.
4. `run261020.sh` (V100, 4 cards): pass 1 + support, then e30 at wz 1e6 / 5e6 / 2e7 / 1e8.
   `--ys-c 0.98` = mean of the four tile-centre ys (the same rule gives 0.85 / 0.70 for runs 1 / 2).
5. `tilt_261020.bsub`: `04_fibre_direction.py` for runs 1, 2 and 261020 plus `compare_runs_rows.py`
   (one row per run); `side_cut_tilt.py` measures the tilt in the recon side cuts.

Result: CNR as run 2 (2.61 at wz 5e6), but the fibres appear as streaks, not round dots. The view
method finds its minimum on the edge of the view grid, so the tilt exceeds the steepest view
(atan(19 x 10 / 1124.46) = 9.6 deg). Side cut: 9.8 deg; the same method reads 5.4 deg on run 1 where
the views give 7.5 to 8.0 deg, so the tilt is about 13 to 14.5 deg (extrapolation from runs 1 and 2:
14.5 deg).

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

## Carbon-fibre rod (cf_run, 2026-11-26/27): `carbon_261125/`

Same 2 x 2-tile format at M 22.32, but 120 s projections written as 1 s frames, 60 s flats, uint32 counts,
and a crash + restart. `carbon_261125/c01_load_carbon.py` replaces steps 1 to 4; `recon261008.py` takes
`--exp 120 --flat-exp 60 --zs-c`. Full instructions: `carbon_261125/README.md`.

## 261113 (glass-fibre bar, run 3): `rod_261113/`

Analysis, whole-bar reconstruction and beam-hardening scripts for the 30 mm glass-fibre bar scanned in four
stepped volumes. See `rod_261113/README.md` for the layout, run order and the `ROD261113_ROOT` variable.
