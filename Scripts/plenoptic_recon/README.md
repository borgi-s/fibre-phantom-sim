# plenoptic_recon

Real-data plenoptic reconstruction. Reproduces the published 260703 glass-fibre volume from a
YAML recipe (same numerics as the Aug 2026 cleaned notebook, which this package supersedes).
Geometry and ASTRA operators come from `phantom_sim.geometry`; both packages live under `Scripts/`.

## Install
Python >= 3.10 with `torch` (CUDA), `astra-toolbox`, `numpy`, `scipy`, `opencv-python`, `pyyaml`.
`info` and `compare` (on `.npy`) need no GPU. Always run from the `Scripts/` directory (the import root).
scipy is imported before torch on purpose (CXXABI error otherwise on the cluster).

## Commands
```
cd Scripts
python -m plenoptic_recon info    --recipe paper_260703
python -m plenoptic_recon run     --recipe paper_260703 --planes 0 --out /path/out [--n-iter N] [--data-root DIR] [--name NAME]
python -m plenoptic_recon compare A.pt B.pt --crop 50       # corr, rel_l2, max_abs, means on the interior
```
`--recipe` takes a path or a bare name from `plenoptic_recon/recipes/`. Output per run:
`<name>_<YYYY-MM-DD>.pt` (`{"tensor", "metadata"}`, never overwritten: `_1`, `_2`, ...) and
`<same stem>.meta.json`; `output.save_npy: true` also writes `.npy`.

Published plane sets (`--planes`; 0-based indices of the four xs planes):

| volume | planes |
|---|---|
| Zpos1 | 0 |
| Zpos1and2 | 0 1 |
| Zpos1and2and3 | 0 1 2 |
| Zpos1and2and3and4 | 0 1 2 3 |

The output name follows `--planes` (the `Zpos1` tag of the recipe name is rewritten) unless `--name` is given.

## Cluster
Env: `/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis/envs/pleno_v100` (torch 2.0.1+cu118, astra 2.3.1, PyYAML, OpenCV). Its astra build has no V100 kernels ("CUDA error 209: no kernel image"), so use an A100. Any env with torch + astra-toolbox (cuda) + PyYAML + opencv-python works.

A100 interactive (shared node, run inside tmux on login2; pick the idle card with `nvidia-smi`):
```
bsub -q gpua100i -app amperesh -gpu "num=2:mode=shared" -n 8 -R "span[hosts=1]" -Is bash
export CUDA_VISIBLE_DEVICES=1 XDG_CACHE_HOME=/tmp/${USER}_xdg PYTHONUNBUFFERED=1
```
ASTRA does not raise on GPU out-of-memory: it prints `CUDA error` lines and returns zeros. Grep the log for `CUDA error` before trusting a result.
A100 batch: `lsf/paper_260703.bsub` (set `PLANES="0"` etc. in the environment).

## Tests
```
cd Scripts
python -m pytest plenoptic_recon/tests -q                       # CPU tests
python -m pytest plenoptic_recon/tests -q -m cuda               # GPU smoke (cluster)
PLENO_REGRESSION=1 python -m pytest plenoptic_recon/tests -q -m slow   # full paper run, corr >= 0.99 vs reference
```

## Known facts
- The multibang penalty is implemented but inactive in the paper: it is gated at iteration 500 and the run is 200 iterations.
- `geom_from_poslog: false` (paper) uses source/detector travel 22.0 / 177.4 mm; the poslogs measure 22.20 / 167.80 mm
  (`recipes/paper_260703_poslog_travel.yaml`). The paper numbers are the published ones.
- One Adam step is taken per plane per iteration; the scheduler sees the loss averaged over planes.
- `solver.kind: cg` (CG + z penalty via `phantom_sim.fastrecon`) is a newer recipe, not used in the paper.
- YAML gotcha: write `5.0e+3`, not `5.0e3` (PyYAML reads the latter as a string; the loader coerces it back for numeric keys).
