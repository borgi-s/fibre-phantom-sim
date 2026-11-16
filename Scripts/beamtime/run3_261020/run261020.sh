#!/bin/bash
# 261020 beamtime run (cube tilt about 13 deg, tzs -7). Same driver and recipe as run 2 (run261012.sh).
# Run INSIDE an interactive V100 session (4 shared cards), from tmux on login2:
#   tmux new -d -s b2620 "bash -lc 'export ESUB_BYPASS=1 ESUB_QUIET=1; FRONT=<um> BACK=<um> bsub -q gpuvoltasxm2i \
#     -app voltash -gpu \"num=4:mode=shared\" -n 8 -R \"span[hosts=1]\" -Is -J b2620 \
#     bash <W>/run261020.sh ALL 2>&1 | tee <W>/logs/all.log'"
# Run-specific values (from the 261020 data, see logs/prep*.log):
#   ys_c 0.98 = mean of the four tile-centre ys (same rule gives 0.85 / 0.70 for runs 1 / 2); zs_c -3.7 (default)
#   cflat.json from qc/qc.json; flat row 0 rebuilt from run 1 (17_fix_flat_row0.py, as run 2)
#   FRONT / BACK (um): support depth from the refocus sharpness plateau (refocus_sharpness.py)
set -uo pipefail
B=/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis
W=$B/handoff_2026-11/work/261020
S=$B/handoff_2026-11/code/fibre-phantom-sim/Scripts
C=$S/beamtime/run2_261012
cd $W
export XDG_CACHE_HOME=/tmp/${USER}_xdg CUDA_CACHE_PATH=/tmp/${USER}_cudacache MPLCONFIGDIR=/tmp/${USER}_mpl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONPATH=$S
mkdir -p "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
source /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/miniconda3/etc/profile.d/conda.sh
conda activate $B/envs/pleno_v100_min
D=data
R=results
L=logs
mkdir -p $R $L
FRONT=${FRONT:?set FRONT (um)}; BACK=${BACK:?set BACK (um)}
COMMON="--ys-c 0.98 --cflat-json $D/cflat.json --badpix badpix_proj.npy"
echo "Node $(hostname) $(date)  FRONT=$FRONT BACK=$BACK"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

run() {  # run <gpu> <name> <args...>; skips finished runs, fails on silent ASTRA OOM
  local g=$1 n=$2; shift 2
  if [ -f $R/$n/summary.json ]; then echo "SKIP $n"; return 0; fi
  CUDA_VISIBLE_DEVICES=$g python -u $C/recon261008.py --data $D --out $R --run $n $COMMON "$@" > $L/$n.log 2>&1
  local rc=$?
  if grep -q "CUDA error" $L/$n.log; then echo "FAIL $n (CUDA error, see $L/$n.log)"; rm -f $R/$n/summary.json; return 1; fi
  echo "RUN $n rc=$rc $(tail -1 $L/$n.log)"; return $rc
}

stageP() {
  run 0 pass1 --wz 5e6 --n-iter 5
  python $C/make_support_zr.py $R/pass1/support.npz $R/support_sdd1124.npz 1124.46 650 2.0 -66.0 $FRONT $BACK
}
stageA() {  # 30 s, the run 2 smoothing settings
  local S2=$R/support_sdd1124.npz N="--n-iter 250"
  ( run 0 e30_raw_wz5e6 --wz 5e6 --support $S2 $N --save-full ) &
  ( run 1 e30_raw_wz2e7 --wz 2e7 --support $S2 $N ) &
  ( run 2 e30_raw_wz1e8 --wz 1e8 --support $S2 $N ) &
  ( run 3 e30_raw_wz1e6 --wz 1e6 --support $S2 $N ) &
  wait
}
case "$1" in
  P) stageP ;;
  A) stageA ;;
  ALL) stageP && stageA ;;
esac
echo "STAGE $1 DONE $(date)"
