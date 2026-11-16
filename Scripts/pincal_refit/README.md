# Pin-calibration geometry refit

Refit of the plenoptic geometry (magnification M, detector sign and offsets) from a pin-tip
calibration scan and from an independent plenoptic scan of a glass-fibre cube.

Data location: set `PLENO_DATA_DIR` (default `data`, relative to the current directory). Expected layout:

- `$PLENO_DATA_DIR/Calibration/260507_Geometry_Pin/` (used by `common.py`, `dump_meta.py`)
- `$PLENO_DATA_DIR/Data/250905_Plenoptic_Scan_Glassfiber_Cube_Al0p5mm/` (used by `scan_drift.py`,
  `scan_grid.py`, `scan_look.py`)

Outputs (JSON, figures) are written next to the scripts. `tips.json`, `pairfit.json` and `final.json`
are results of earlier runs; the `fig_*` scripts read them. Figures are not stored in the repository.
