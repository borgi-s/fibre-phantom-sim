# Run 3 (261113): 30 mm glass-fibre bar

Scan 261113: a square glass-fibre bar (about 1.27 x 1.09 mm cross-section, 30 mm long) imaged along its
length with the plenoptic array. Four volumes V0..V3 were taken with the bar stepped along the beam at
xs = 117.0 / 120.75 / 124.5 / 128.25 mm (measured xs step 3.710 mm), each on a 21 x 21 grid, M about 9.5.
Because the bar is much longer than the in-focus slab, the reconstruction models the whole bar
(a 1.2 mm slab at 5 um around the focal plane, the rest of the bar as free 5 um x 0.1 mm thin planes with a
matched projector, a polychromatic g(L) for beam hardening, per-view background and per-view shifts).

## Layout

- `analysis/`: raw-data extraction, QC, refocus and cross-volume scripts (`s*`) and recon diagnostics (`r*`).
- `recon/`: GPU reconstruction (cluster, CUDA/ASTRA).
- `beam_hardening/`: beam-hardening study (`b*` scripts, shared modules `bh_geom.py`, `bh_spec.py`).

All scripts take input/output directories on the command line, except the `b*` scripts, which read and write
under one root directory given by the environment variable `ROD261113_ROOT` (default: current working
directory). That root holds `npy/` (from `s02`), `recon/` (single-volume recon results, `V0_r8_wall/mask_pass2.npy`
is read) and `beam_hardening/` (with `npy_tmp/`, `red/`, `figs/`, created by the scripts).

## Run order

Always run with `python -I` from the script's own folder.

1. `analysis/s00_list_zip.py` ZIP: list the archive. `s01_extract_and_tags.py ZIP OUT`: extract.
2. `s02_load_raw.py RAWDIR OUT`: raw Event frames to `OUT/npy/{flats,V0..V3}.npy` (21,21,256,256).
3. `s03_qc.py OUT`: timing, grid order, flats, bad pixels, transmission. `s04b_pairing_visual.py OUT`, then
   `s04_refocus.py OUT`: refocus stacks.
4. `s05_per_volume.py OUT`, `s06_cross_volume.py OUT`: per-volume and cross-volume analysis.
   `s07_edge_widths.py`, `s08_v3_end_check.py`, `s09_v3_end_depth.py` (all take `OUT`): edge widths and V3 end-face checks.
5. `recon/recon_rod261113.py`: single-volume whole-bar reconstruction (`--data --out --run --vol --exp --gfac
   --bar-up-mm --rect ...`). `recon/recon_rod_joint.py`: joint reconstruction of the four volumes (needs the
   single-volume results via `--prev`). `recon/run_rod261113.sh STAGE`: cluster driver with the per-volume
   constants and all recon stages (`ALL`, `S` smoke, `A`, `J4`, ...); `GPUS=lsf` uses the cards LSF assigned,
   `GPUS="0 1"` picks cards by hand. The cluster paths in it are kept as is, and it expects the scripts in
   `rod261113/` next to the data on the cluster. `recon/test_planeop.py` checks the matched thin-plane projector
   against ASTRA and its adjointness (CUDA).
6. `analysis/r01..r11`: recon diagnostics and comparisons (residual maps, slices, wz comparison, comparison
   with the 260703 reference, shift map, split-half, dots region, tilt map, voxel-size comparison, noise
   floor, variant comparison). Each takes the recon results directory as first argument; see its docstring.
   `r12_splithalf_diag.py`, `r13_volume_registration.py`, `r14_splithalf_crops.py` (args: results dir, output
   file) and `r15_splithalf_figure.py DIR`: joint vs single split-half diagnostics (signal / noise per period,
   cross-volume registration, figure). Result 2026-11-18: the joint recon blurs (fibre-band rho_half V0 0.899
   joint vs 0.915 single), so the single-volume recons are the final set.
7. `beam_hardening/`: `b01_load_itot.py RAW OUT` (integrated ToT), `b00_*` checks, `b02_flats.py`,
   `b03_reduce.py` (and `b03b_merge.py` to merge per-volume partials), `b04_data_tests.py`,
   `b05_poly_fits.py`, `b06_floor_tests.py`, `b07_plot_gm_style.py` (figure).

## Results

Results, logs and reports are on the cluster in `analysis/handoff_2026-11/work/261113/`.
