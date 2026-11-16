#!/bin/bash
# 261008 beamtime recons. Run INSIDE an interactive V100 session (4 shared cards), from tmux on login2:
#   tmux new -d -s b261 "bash -lc 'export ESUB_BYPASS=1 ESUB_QUIET=1; bsub -q gpuvoltasxm2i -app voltash \
#     -gpu \"num=4:mode=shared\" -n 8 -R \"span[hosts=1]\" -Is -J b261 bash beam261008/run261008.sh A \
#     2>&1 | tee beam261008/logs/stageA.log'"
# Stage A: smoke, first pass (support), smoothing-weight sweep, raw vs model flats, SDD 1124 vs 1171 (30 s data).
# Stage B: exposure ladder 1/5/10/30 s with the weight scaled to each exposure's noise (KPS2 = wz / noise var).
set -uo pipefail
B=/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis
W=$B/sina_workspace_fast
cd $W
export XDG_CACHE_HOME=/tmp/${USER}_xdg CUDA_CACHE_PATH=/tmp/${USER}_cudacache MPLCONFIGDIR=/tmp/${USER}_mpl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONPATH=$W
mkdir -p "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
source /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/miniconda3/etc/profile.d/conda.sh
conda activate $B/envs/pleno_v100_min
D=beam261008/data
R=beam261008/results
L=beam261008/logs
echo "Node $(hostname) $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

run() {  # run <gpu> <name> <args...>; skips finished runs, fails on silent ASTRA OOM
  local g=$1 n=$2; shift 2
  if [ -f $R/$n/summary.json ]; then echo "SKIP $n"; return 0; fi
  CUDA_VISIBLE_DEVICES=$g python -u beam261008/recon261008.py --data $D --out $R --run $n "$@" > $L/$n.log 2>&1
  local rc=$?
  if grep -q "CUDA error" $L/$n.log; then echo "FAIL $n (CUDA error, see $L/$n.log)"; rm -f $R/$n/summary.json; return 1; fi
  echo "RUN $n rc=$rc $(tail -1 $L/$n.log)"; return $rc
}

case "$1" in
  A)
    S4=$R/support_sdd1124.npz; S7=$R/support_sdd1171.npz; N="--n-iter 250"
    ( run 0 e30_raw_wz5e6 --wz 5e6 --support $S4 $N; run 0 e30_raw_wz1e6 --wz 1e6 --support $S4 $N; run 0 e30_raw_wz1e8 --wz 1e8 --support $S4 $N ) &
    ( run 1 e30_model_wz5e6 --flat model --wz 5e6 --support $S4 $N; run 1 e30_model_wz1e6 --flat model --wz 1e6 --support $S4 $N ) &
    ( run 2 e30_raw_wz2e7 --wz 2e7 --support $S4 $N; run 2 e30_model_wz2e7 --flat model --wz 2e7 --support $S4 $N ) &
    ( run 3 e30_raw_wz5e6_sdd1171 --wz 5e6 --sdd 1171.57 --support $S7 $N; run 3 e30_model_wz5e6_sdd1171 --flat model --wz 5e6 --sdd 1171.57 --support $S7 $N ) &
    wait ;;
  B)
    # exposure ladder, raw flats; fixed wz 5e6 and wz scaled to each exposure's noise (KPS2 = wz / noise var)
    K=${KPS2:?set KPS2}; SUP=$R/support_sdd1124.npz; N="--n-iter 250"
    ( run 0 e01_raw_wz5e6 --exp 1 --wz 5e6 --support $SUP $N; run 0 e01_raw_k --exp 1 --wz-per-s2 $K --support $SUP $N ) &
    ( run 1 e05_raw_wz5e6 --exp 5 --wz 5e6 --support $SUP $N; run 1 e05_raw_k --exp 5 --wz-per-s2 $K --support $SUP $N ) &
    ( run 2 e10_raw_wz5e6 --exp 10 --wz 5e6 --support $SUP $N; run 2 e10_raw_k --exp 10 --wz-per-s2 $K --support $SUP $N ) &
    ( run 3 e30_raw_wz5e6_full --wz 5e6 --support $SUP $N --save-full ) &
    wait ;;  C)
    # final 30 s volume with the extra bad pixels masked (found by 12_find_bad_pixels.py)
    SUP=$R/support_sdd1124.npz
    run 0 e30_raw_wz5e6_bp --wz 5e6 --support $SUP --n-iter 250 --badpix badpix_proj.npy --save-full ;;
  D)
    # same as C after replacing the 3x3-median bad-pixel repair by a fill from good neighbours
    # (the 7 and 5 pixel dead clusters kept their clipped value with the median and focused into bright dots)
    SUP=$R/support_sdd1124.npz
    run 0 e30_raw_wz5e6_fix --wz 5e6 --support $SUP --n-iter 250 --badpix badpix_proj.npy --save-full ;;
esac
echo "STAGE $1 DONE $(date)"
