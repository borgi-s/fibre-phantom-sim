#!/bin/bash
# 261012 beamtime run 2 (cube rotated 8 deg, fibres along the beam). Same driver as run 1.
# Run INSIDE an interactive V100 session (4 shared cards), from tmux on login2:
#   tmux new -d -s b262 "bash -lc 'export ESUB_BYPASS=1 ESUB_QUIET=1; bsub -q gpuvoltasxm2i -app voltash \
#     -gpu \"num=4:mode=shared\" -n 8 -R \"span[hosts=1]\" -Is -J b262 bash beam261012/run261012.sh ALL \
#     2>&1 | tee beam261012/logs/all.log'"
# P: first pass for the outline, then support restricted to the refocus depth (FRONT/BACK um).
# A: smoothing sweep at 30 s (incl. 4e8: stronger smoothing should be harmless with aligned fibres).
# B: exposure ladder 1/5/10 s at wz 5e6 (run 1 setting), wz 2e7 and wz scaled to noise (K as run 1).
set -uo pipefail
B=/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis
W=$B/sina_workspace_fast
cd $W
export XDG_CACHE_HOME=/tmp/${USER}_xdg CUDA_CACHE_PATH=/tmp/${USER}_cudacache MPLCONFIGDIR=/tmp/${USER}_mpl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONPATH=$W
mkdir -p "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
source /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/miniconda3/etc/profile.d/conda.sh
conda activate $B/envs/pleno_v100_min
D=beam261012/data
R=beam261012/results
L=beam261012/logs
mkdir -p $R $L
FRONT=${FRONT:?set FRONT (um)}; BACK=${BACK:?set BACK (um)}; K=9.77e9
COMMON="--ys-c 0.70 --cflat-json $D/cflat.json --badpix badpix_proj.npy"
echo "Node $(hostname) $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

run() {  # run <gpu> <name> <args...>; skips finished runs, fails on silent ASTRA OOM
  local g=$1 n=$2; shift 2
  if [ -f $R/$n/summary.json ]; then echo "SKIP $n"; return 0; fi
  CUDA_VISIBLE_DEVICES=$g python -u beam261012/recon261008.py --data $D --out $R --run $n $COMMON "$@" > $L/$n.log 2>&1
  local rc=$?
  if grep -q "CUDA error" $L/$n.log; then echo "FAIL $n (CUDA error, see $L/$n.log)"; rm -f $R/$n/summary.json; return 1; fi
  echo "RUN $n rc=$rc $(tail -1 $L/$n.log)"; return $rc
}

stageP() {
  run 0 pass1 --wz 5e6 --n-iter 5
  python beam261012/make_support_zr.py $R/pass1/support.npz $R/support_sdd1124.npz 1124.46 650 2.0 -66.0 $FRONT $BACK
}
stageA() {
  local S=$R/support_sdd1124.npz N="--n-iter 250"
  ( run 0 e30_raw_wz5e6 --wz 5e6 --support $S $N --save-full; run 0 e30_raw_wz4e8 --wz 4e8 --support $S $N ) &
  ( run 1 e30_raw_wz1e6 --wz 1e6 --support $S $N ) &
  ( run 2 e30_raw_wz2e7 --wz 2e7 --support $S $N ) &
  ( run 3 e30_raw_wz1e8 --wz 1e8 --support $S $N ) &
  wait
}
stageB() {
  local S=$R/support_sdd1124.npz N="--n-iter 250"
  ( run 0 e01_raw_wz5e6 --exp 1 --wz 5e6 --support $S $N; run 0 e01_raw_wz2e7 --exp 1 --wz 2e7 --support $S $N; run 0 e01_raw_k --exp 1 --wz-per-s2 $K --support $S $N ) &
  ( run 1 e05_raw_wz5e6 --exp 5 --wz 5e6 --support $S $N; run 1 e05_raw_wz2e7 --exp 5 --wz 2e7 --support $S $N; run 1 e05_raw_k --exp 5 --wz-per-s2 $K --support $S $N ) &
  ( run 2 e10_raw_wz5e6 --exp 10 --wz 5e6 --support $S $N; run 2 e10_raw_wz2e7 --exp 10 --wz 2e7 --support $S $N; run 2 e10_raw_k --exp 10 --wz-per-s2 $K --support $S $N ) &
  wait
}
case "$1" in
  P) stageP ;;
  A) stageA ;;
  B) stageB ;;
  ALL) stageP && stageA && stageB ;;
esac
echo "STAGE $1 DONE $(date)"
