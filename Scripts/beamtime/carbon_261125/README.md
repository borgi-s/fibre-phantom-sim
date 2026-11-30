# Carbon-fibre rod run (cf_run, November 2026)

Plenoptic scan of a carbon-fibre rod (CFRP) at M about 22, in the same 2 x 2-tile format as runs 261008 /
261012 / 261020, so it reuses the run 2 reconstruction (`../run2_261012/recon261008.py`). This folder holds
the detector checks done before the run, the loader for the run data and the cluster drivers.
There is no notebook for this run; the scripts below are the whole pipeline.

## The scan

| Item | Value |
|---|---|
| Sample | carbon-fibre rod, cross-section about 1.11 x 1.22 mm (plen_edges at M 22.32), LONG along the beam (front end roughly 10 mm upstream of the stage reference) |
| Command | `cf_run -0.095 0.167 22.32 0.45 120 60` in `plenoptic_carbon.mac` (wrapper of `plen_exp1_all`) |
| Centre | ys_c -0.095, zs_c 0.167 (centred 2026-11-26); tilts centred by hand, tzs and tilts not moved |
| Sample position | xs 49.0, M 22.32 = 1124.46 / 50.37 (focus at the stage reference; a choice, see below) |
| Geometry | SDD 1124.46 mm (pin-calibration refit), pixel 55 um, 256 x 256 |
| Grid | 21 x 21 detector/source grid at 19 mm pitch (yd, zd), 2 x 2 tiles at +-0.225 mm (tile step 0.45 mm, FOV 0.631 mm per tile) |
| Exposure | projections 120 s, flats 60 s (flat grid with the sample 5 mm down in zs), centre flats `CFlat_pre`, `CFlat_flatsdone`, `CFlat_T1..T4`, `CFlat_end` at 60 s; 15 min source warm-up before the first image |
| Frames | every image is written as 1 s frames (`..._e120s_<date>_<NN>_Event.txt`, one poslog per image): the Timepix3 Event counter is 10 bit (max 1023) and overflows above about 1.6 s at this flux |
| Source / detector | 110 kV / 66 uA (`xrgui 110 66`), threshold 3.0024 keV, no Al; open beam about 640 counts/px/s at the centre, corners 0.70 (zd -190) / 0.96 (zd +190) of the centre |
| Counts | about 77k open-beam counts per pixel per 120 s view (above uint16); transmission through the rod about 0.11 |
| Timing | started Thu 2026-11-26 about 10:59, planned 80.1 h; the run CRASHED and was RESTARTED on Fri 2026-11-27. The data arrive after 2026-11-30 |
| Size (estimate) | about 239k frames: roughly 140 GB unpacked, roughly 50 GB zipped (from the test_003 ratio) |

Detector remount (before the run, see `detcheck.py` / `hrcheck.py` results): another user remounted the
detector on 2026-11-24. Measured against the helical CT: content shift +4.6 rows / +4.8 cols px (about
0.25 mm each way), constant over the rotation, scale 1.000 (SDD unchanged), detector roll against the yd /
zd motion -1.0 to -1.4 deg, yd step scale 0.994, zd step scale 0.916 (low xs) vs 1.002 (high xs, drift
affected), not resolved. The roll and the zd scale are not modelled in `recon261008.py`.

## What is different from runs 1 / 2 (and handled)

1. Frames: `01_load_raw_to_npy.py` does not read per-frame files. Use `c01_load_carbon.py`, which sums the
   frames, stores uint32, reads the zip directly, and writes everything `recon261008.py` needs
   (`flats.npy`, `proj_Proj_T{1..4}_e120.npy`, `motors.npz`, `badpix.npy`, `badpix_proj.npy`, `cflat.json`,
   `meta.json`, `qc.json`). So `02_quality_checks.py`, `12_find_bad_pixels.py` and `prep_motors.py` (all
   hard-wired to 30 s) are not needed.
2. Crash and restart: the zip may hold a partial first attempt. The loader keeps the NEWEST image per grid
   position and lists repeats in `qc.json` (`duplicates_dropped`). If the restart used a different centre
   or exposure, pass `--after <restart time, yy_mm_dd_hh_mm_ss>` so nothing from the first attempt is mixed
   in. Check `qc.json`: `missing` must be 0 for every stack; `kV_uA` 110 / 66; `threshold_keV` 3.0;
   `frames_per_image` 120 (proj) / 60 (flat); `frame_p999_counts_median_max` well below 1023.
3. Exposures: flats 60 s, projections 120 s. `recon261008.py` gained `--flat-exp` (default 30) and `--zs-c`
   (default -3.7); `03_tile_registration.py` takes the exposure as an optional third argument and
   `07_refocus_stacks.py` takes optional M, flat exposure and a tile-offset json.

## Run order (cluster)

Paths: `H = /dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis/handoff_2026-11`,
work folder `H/work/carbon/`, scripts in `H/code/fibre-phantom-sim/Scripts/beamtime/`.

0. Upload the zip to `H/laptop_archive/raw/` with scp via `transfer.gbar.dtu.dk`, compare the byte size on
   both sides (the project quota is invisible to `df` and has truncated files silently), then
   `chgrp 3dim-170` and `chmod g+rw` it. Do not unzip it. Fill in `raw` and the unknowns in
   `H/catalog/scans/261126_carbon.scan.yaml` and rerun `python H/catalog/make_data_links.py`.
1. `cp` `prep_carbon.bsub` and `run_carbon.sh` to `H/work/carbon/`, then on login2:
   `export ZIP=H/laptop_archive/raw/<zip> AFTER=; bsub < prep_carbon.bsub` (CPU, 8 cores). Writes `data/`,
   `data/centre.txt` (mean tile-centre ys / zs, expected -0.095 / 0.167) and `qc/tile_registration.txt`.
   Read `data/qc.json` before going on.
2. Tile offsets: from `qc/tile_registration.txt` take the T1 -> T2 / T3 / T4 lines at grid `10 10`; each
   prints `(ncc, dr, dc)`; write `qc/tile_offsets.json` as `{"1": [0, 0], "2": [dr, dc], "3": [...], "4": [...]}`.
   Expected about 0.45 x 22.32 / 0.055 = 183 px along one axis per tile step (run 2 at M 22.8: 187).
3. Refocus and support depth (CPU): `python run2_261012/07_refocus_stacks.py data refocus 120 22.32 60
   qc/tile_offsets.json`, then `python run3_261020/refocus_sharpness.py refocus 120`. Run 2 rule: FRONT /
   BACK = the 0.9 crossings of the sharpness curve minus 28 / 12 um.
4. GPU: `run_carbon.sh S` (smoke), then `FRONT=.. BACK=.. run_carbon.sh ALL` in an interactive V100
   session (command in the script header): pass 1 + support, then a wz sweep 1e6 / 5e6 / 2e7 / 1e8 at
   250 iterations. Run 2 chose wz 2e7; with 4x the exposure the best weight may be lower.

## Not fully investigated

- The rod is long along the beam, the reconstruction volume is a 1.3 mm slab (650 x 2 um) around the
  focal plane. On the 30 mm glass bar (run 3, `../rod_261113/`) a slab-only model failed and the whole bar
  had to be modelled (free thin planes outside the slab, polychromatic g(L), per-view background and
  shifts). Expect the same here; `rod_261113/recon/recon_rod261113.py` is the starting point. The slab
  recon of this folder is a first look and a data check, not the final answer.
- The in-focus magnification: M 22.32 puts the focus at the stage reference. The corner images of the long
  rod show only oblique fibre streaks, so plen_corners could not measure M; the edge-step estimates (17 to
  34) were motor-noise limited.
- Carbon contrast: the carbon / epoxy contrast is far lower than glass (simulation exp10,
  `Scripts/phantom_sim`, CFRP at M 22 with 2 x 2 tiles: at I0 12.5k the corr peaks then overfits; TV 1e5
  helped; phase retrieval (Paganin) was a dead end, the edge phase along fibres over the path length is far
  outside its validity). Do not apply phase retrieval to the real data.
- Beam spectrum: since the technician changed the tube on 2026-11-24 the spectrum differs from the earlier
  runs (glass bar -ln T 0.31 now vs 0.23 in the helical CT at nominally the same setting).

## Files

| File | What |
|---|---|
| `c01_load_carbon.py` | run zip or folder -> indexed uint32 stacks + motors + bad pixels + cflat.json + qc.json |
| `prep_carbon.bsub` | CPU job: c01, centre, tile registration |
| `run_carbon.sh` | GPU driver (stages S, P, A, ALL) for `recon261008.py` with the carbon constants |
| `detcheck.py` | detector check after the remount (cf_flat5 / cf_detcheck images vs the helical CT flats) |
| `hrcheck.py` | helical-repeat check (cf_helrepeat images vs the same helical CT views: shift, rotation, scale) |

The SPEC macro `plenoptic_carbon.mac` (cf_travel, cf_flat5, cf_detcheck, cf_helrepeat, cf_run_info,
cf_run) is in `handoff_2026-11/reference/macros/` on the cluster, not in this repository.
