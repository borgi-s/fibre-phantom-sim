#!/bin/bash
# Carbon-rod run (cf_run -0.095 0.167 22.32 0.45 120 60): first reconstruction with the run 2 / 261020
# 4-tile CG recipe. Run INSIDE an interactive V100 session (4 shared cards), from tmux on login2:
#   tmux new -d -s carbon "bash -lc 'export ESUB_BYPASS=1 ESUB_QUIET=1; FRONT=<um> BACK=<um> bsub -q gpuvoltasxm2i \
#     -app voltash -gpu \"num=4:mode=shared\" -n 8 -R \"span[hosts=1]\" -Is -J carbon \
#     bash <W>/run_carbon.sh ALL 2>&1 | tee <W>/logs/all.log'"
# Needs prep_carbon.bsub first (data/, data/centre.txt). Run-specific values:
#   EXP 120 s projections, FLAT_EXP 60 s flats, M 22.32 (focus at the stage reference, a choice: the rod
#   is long along the beam, see README), SDD 1124.46, depth offset 0 (M was defined at the volume centre).
#   YS_C / ZS_C from data/centre.txt (cf_run centre -0.095 / 0.167).
#   FRONT / BACK (um): support depth; rule from run 2 = 0.9 crossings of the refocus sharpness curve
#   (refocus/sharpness.json) minus 28 / 12 um. If the curve has no plateau (long rod), start with
#   FRONT=-600 BACK=600 and read the README.
set -uo pipefail
B=/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis
W=$B/handoff_2026-11/work/carbon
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
read -r _ YS_C _ ZS_C < $D/centre.txt
FRONT=${FRONT:?set FRONT (um)}; BACK=${BACK:?set BACK (um)}
COMMON="--exp 120 --flat-exp 60 --mag 22.32 --depth-off-mm 0.0 --ys-c $YS_C --zs-c $ZS_C --cflat-json $D/cflat.json --badpix badpix_proj.npy"
echo "Node $(hostname) $(date)  YS_C=$YS_C ZS_C=$ZS_C FRONT=$FRONT BACK=$BACK"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

run() {  # run <gpu> <name> <args...>; skips finished runs, fails on silent ASTRA OOM
  local g=$1 n=$2; shift 2
  if [ -f $R/$n/summary.json ]; then echo "SKIP $n"; return 0; fi
  CUDA_VISIBLE_DEVICES=$g python -u $C/recon261008.py --data $D --out $R --run $n $COMMON "$@" > $L/$n.log 2>&1
  local rc=$?
  if grep -q "CUDA error" $L/$n.log; then echo "FAIL $n (CUDA error, see $L/$n.log)"; rm -f $R/$n/summary.json; return 1; fi
  echo "RUN $n rc=$rc $(tail -1 $L/$n.log)"; return $rc
}

stageS() {  # smoke: a few iterations, checks data loading and geometry only
  run 0 smoke --wz 5e6 --n-iter 3 --smoke
}
stageP() {
  run 0 pass1 --wz 5e6 --n-iter 5
  python $C/make_support_zr.py $R/pass1/support.npz $R/support_sdd1124.npz 1124.46 650 2.0 0.0 $FRONT $BACK
}
stageA() {  # wz sweep as 261020 (absolute weights; 4x the exposure of run 2, so the best wz may shift)
  local S2=$R/support_sdd1124.npz N="--n-iter 250"
  ( run 0 e120_wz5e6 --wz 5e6 --support $S2 $N --save-full ) &
  ( run 1 e120_wz2e7 --wz 2e7 --support $S2 $N --save-full ) &
  ( run 2 e120_wz1e8 --wz 1e8 --support $S2 $N ) &
  ( run 3 e120_wz1e6 --wz 1e6 --support $S2 $N ) &
  wait
}
case "$1" in
  S) stageS ;;
  P) stageP ;;
  A) stageA ;;
  ALL) stageP && stageA ;;
esac
echo "STAGE $1 DONE $(date)"
