#!/bin/bash
# Long glass rod simulation (Plenoptics_longrod_sim_plan_2026-10-19.md): can a 1 mm slab in the middle of a
# long rod be reconstructed as well as the 1 mm cube of run 2 when the rest of the rod is in every view?
# Run INSIDE an interactive V100 session (4 shared cards), from tmux on login2:
#   tmux new -d -s longrod "bash -lc 'export ESUB_BYPASS=1 ESUB_QUIET=1; bsub -q gpuvoltasxm2i -app voltash \
#     -gpu \"num=4:mode=shared\" -n 8 -R \"span[hosts=1]\" -Is -J longrod bash longrod/longrod_interactive.sh ALL \
#     2>&1 | tee longrod/logs/all.log'"
# Stages: SMOKE (tiny rod, 3 x 3 grid, few iterations; run this first), N0 (noise-free), N1 (Poisson, counts
# 3100 x exp(-p_1mm)), ALL = SMOKE then N0 then N1.
# N0 / N1: rod lengths L = 1, 5, 10, 20 mm; L = 1 is the control (slab only, faces known), L > 1 has variants
# a (slab only), b (slab + two outer blocks), c (slab + scalar uniform-rod term). One recon per GPU card:
# one worker per rod length, so the GT cache of a length is never built twice concurrently (L = 1 shares the
# slab of the others but is keyed by its own length).
set -uo pipefail
B=/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis
W=$B/sina_workspace_fast
cd $W
export XDG_CACHE_HOME=/tmp/${USER}_xdg CUDA_CACHE_PATH=/tmp/${USER}_cudacache MPLCONFIGDIR=/tmp/${USER}_mpl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONPATH=$W
mkdir -p "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
source /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/miniconda3/etc/profile.d/conda.sh
conda activate $B/envs/pleno_v100_min
R=longrod/results
L=longrod/logs
C=longrod/cache
mkdir -p $R $L $C
WZ=${WZ:-2e7}      # --wz-real (run-2 units)
WZO=${WZO:-2e7}    # --wz-outer-real
NITER=${NITER:-300}
echo "Node $(hostname) $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

run() {  # run <gpu> <name> <args...>; skips finished runs, fails on silent ASTRA OOM (zeros, "CUDA error")
  local g=$1 n=$2; shift 2
  if [ -f $R/$n/summary.json ]; then echo "SKIP $n"; return 0; fi
  CUDA_VISIBLE_DEVICES=$g python -u -m phantom_sim.run_plenoptic_longrod --out $R/$n --cache $C "$@" > $L/$n.log 2>&1
  local rc=$?
  if grep -q "CUDA error" $L/$n.log; then echo "FAIL $n (CUDA error, see $L/$n.log)"; rm -f $R/$n/summary.json; return 1; fi
  echo "RUN $n rc=$rc $(tail -1 $L/$n.log)"; return $rc
}

worker() {  # worker <gpu> <noise> <length_mm>: all variants of one rod length on one card
  local g=$1 nz=$2 len=$3 v
  local common="--noise $nz --length-mm $len --wz-real $WZ --wz-outer-real $WZO --n-iter $NITER"
  if [ "$len" = "1" ]; then
    run $g ${nz}_L1_control --variant control $common
  else
    for v in a b c; do run $g ${nz}_L${len}_${v} --variant $v $common; done
  fi
}

stageSmoke() {
  ( run 0 smoke_L1_control --smoke --variant control --length-mm 1 --noise N1 ) &
  ( run 1 smoke_L3_a --smoke --variant a --length-mm 3 --noise N1 ) &
  ( run 2 smoke_L3_b --smoke --variant b --length-mm 3 --noise N1 ) &
  ( run 3 smoke_L3_c --smoke --variant c --length-mm 3 --noise N1 ) &
  wait
}
stageNoise() {  # stageNoise <N0|N1>; card 3 of n-62-20-9 was busy with another user's job (2026-10-19)
  ( worker 0 $1 1; worker 0 $1 20 ) &
  ( worker 1 $1 5 ) &
  ( worker 2 $1 10 ) &
  wait
}
stageD() {  # variant d (outer blocks coupled to the slab, physical z weights), N0 and N1, plus the N1 control
  local common="--wz-real $WZ --wz-outer-real $WZO --n-iter $NITER"
  ( run 0 N1_L1_control --variant control --length-mm 1 --noise N1 $common
    run 0 N0_L20_d --variant d --length-mm 20 --noise N0 $common; run 0 N1_L20_d --variant d --length-mm 20 --noise N1 $common ) &
  ( run 1 N0_L5_d --variant d --length-mm 5 --noise N0 $common; run 1 N1_L5_d --variant d --length-mm 5 --noise N1 $common ) &
  ( run 2 N0_L10_d --variant d --length-mm 10 --noise N0 $common; run 2 N1_L10_d --variant d --length-mm 10 --noise N1 $common ) &
  wait
}
case "$1" in
  SMOKE) stageSmoke ;;
  N0) stageNoise N0 ;;
  N1) stageD ;;  # 2026-10-19: a and b failed noise-free, so the N1 slot runs variant d instead (see stageD)
  D) stageD ;;
  ALL) stageSmoke && stageNoise N0 && stageD ;;
  *) echo "usage: $0 SMOKE|N0|N1|D|ALL"; exit 2 ;;
esac
echo "STAGE $1 DONE $(date)"
