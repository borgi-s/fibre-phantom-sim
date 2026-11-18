#!/bin/bash
# Run 3 (261113 glass-fibre bar) recons. Run INSIDE an interactive V100 session (4 shared cards):
#   tmux new -d -s rod3 "bash -lc 'export ESUB_BYPASS=1 ESUB_QUIET=1; bsub -q gpuvoltasxm2i -app voltash \
#     -gpu \"num=4:mode=shared\" -n 8 -R \"span[hosts=1]\" -Is -J rod3 bash rod261113/run_rod261113.sh ALL \
#     2>&1 | tee rod261113/logs/all.log'"
# S: smoke (V0, 20 um voxels, 3 iterations). A: V0..V3 at wz 2e7 (run-2 units), one card each.
# B: V0 smoothing check (wz 5e6, 8e7) and SDD 1136.5 (depth scale from the measured 3.710 mm step).
set -uo pipefail
B=/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis
W=$B/sina_workspace_fast
cd $W
export XDG_CACHE_HOME=/tmp/${USER}_xdg CUDA_CACHE_PATH=/tmp/${USER}_cudacache MPLCONFIGDIR=/tmp/${USER}_mpl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONPATH=$W
mkdir -p "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
source /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/miniconda3/etc/profile.d/conda.sh
conda activate $B/envs/pleno_v100_min
D=rod261113/data
R=rod261113/results
L=rod261113/logs
mkdir -p $R $L
echo "Node $(hostname) $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader

# per volume: exposure, source factor, upstream end depth (V3 -5.5 mm, step 3.710 mm), pass-1 rectangle
V0="--vol V0 --exp 120 --gfac 0.99849 --bar-up-mm -16.63 --rect=0.0054,-0.0101,1.2706,1.0900"
V1="--vol V1 --exp 90 --gfac 0.99737 --bar-up-mm -12.92 --rect=0.0100,0.0005,1.2459,1.0758"
V2="--vol V2 --exp 90 --gfac 1.00008 --bar-up-mm -9.21 --rect=-0.0004,-0.0138,1.2284,1.0587"
V3="--vol V3 --exp 90 --gfac 1.00213 --bar-up-mm -5.50 --rect=-0.0113,-0.0330,1.2000,1.0639"

run() {  # run <gpu> <name> <args...>; skips finished runs, fails on silent ASTRA OOM
  local g=$1 n=$2; shift 2
  if [ -f $R/$n/summary.json ]; then echo "SKIP $n"; return 0; fi
  CUDA_VISIBLE_DEVICES=$g python -u rod261113/recon_rod261113.py --data $D --out $R --run $n "$@" > $L/$n.log 2>&1
  local rc=$?
  if grep -q "CUDA error" $L/$n.log; then echo "FAIL $n (CUDA error, see $L/$n.log)"; rm -f $R/$n/summary.json; return 1; fi
  echo "RUN $n rc=$rc $(tail -1 $L/$n.log)"; return $rc
}

# shared node: use only cards with < 2 GB in use; jobs are dealt round-robin to them
if [ "${GPUS:-}" = "lsf" ]; then FREE=(${CUDA_VISIBLE_DEVICES//,/ }); elif [ -n "${GPUS:-}" ]; then FREE=($GPUS); else
FREE=($(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2000 {print $1}')); fi
echo "free cards: ${FREE[*]}"
if [ ${#FREE[@]} -eq 0 ]; then echo "no free GPU"; exit 1; fi
pool() {  # pool "name args..." ...
  local n=${#FREE[@]} s j
  local -a jobs=("$@")
  for ((s = 0; s < n; s++)); do
    ( for ((j = s; j < ${#jobs[@]}; j += n)); do eval "run ${FREE[s]} ${jobs[j]}"; done ) &
  done
  wait
}
stageS() { pool 'smoke_V0_r3 $V0 --smoke'; }
stageA() { pool 'V0_r3_wz2e7 $V0 --wz-real 2e7' 'V1_r3_wz2e7 $V1 --wz-real 2e7' 'V2_r3_wz2e7 $V2 --wz-real 2e7' \
                'V3_r3_wz2e7 $V3 --wz-real 2e7'; }
stageB() { pool 'V0_r3_wz5e6 $V0 --wz-real 5e6' 'V0_r3_wz8e7 $V0 --wz-real 8e7' \
                'V0_r3_wz2e7_sdd1136 $V0 --wz-real 2e7 --sdd 1136.5'; }
stageC() { pool 'V0_r3_wz2e9 $V0 --wz-real 2e9' 'V0_r3_wz2e10 $V0 --wz-real 2e10' 'V0_r3_wz2e11 $V0 --wz-real 2e11'; }
N6="--wz-real 2e7 --n-iter 600"
stageD() { pool 'V0_r4_ctrl $V0 $N6' 'V0_r4_rd0.03 $V0 $N6 --ridge 0.03' 'V0_r4_rd0.3 $V0 $N6 --ridge 0.3' \
                'V0_r4_rd0.3_ps10 $V0 $N6 --ridge 0.3 --prism-smooth 10'; }
FR="--wz-real 2e7 --n-iter 600 --ridge 0.03 --outer-model free"
stageE() { pool 'V0_r5_free25 $V0 $FR --free-dz-mm 0.25' 'V0_r5_free10 $V0 $FR --free-dz-mm 0.10' \
                'V0_r5_free25_fwz10 $V0 $FR --free-dz-mm 0.25 --free-wz 10'; }
FR25="$FR --free-dz-mm 0.25"
stageF() { pool 'V0_r6_it0 $V0 $FR25' 'V0_r6_vox2p5 $V0 $FR25 --vox-um 2.5'; }
stageG() { pool 'V0_r6_it1 $V0 $FR25 --view-shifts $R/V0_r6_it0/shifts_total.npy'; }
stageH() { pool 'V0_r6_it2 $V0 $FR25 --view-shifts $R/V0_r6_it1/shifts_total.npy'; }
SH1="--view-shifts $R/V0_r6_it1/shifts_total.npy --outer-lat-um 5"
stageI() { pool 'V0_r7_o5_f25 $V0 $FR --free-dz-mm 0.25 $SH1' 'V0_r7_o5_f10 $V0 $FR --free-dz-mm 0.10 $SH1' \
                'V0_r7_o5_f25_v2p5 $V0 $FR --free-dz-mm 0.25 $SH1 --vox-um 2.5'; }
SH="--view-shifts $R/V0_r6_it1/shifts_total.npy --wall-max-mm 1.0"
stageJ() { pool 'V0_r8_wall $V0 $FR25 $SH' 'V0_r8_wall_fl5 $V0 $FR25 $SH --free-lat-um 5 --free-dss 2'                 'V0_r8_wall_fl5_f10 $V0 $FR --free-dz-mm 0.10 $SH --free-lat-um 5 --free-dss 2'; }
PL="$FR $SH --free-op plane"
stageK() { pool 'V0_r9_pl5_f25 $V0 $PL --free-dz-mm 0.25 --free-lat-um 5' 'V0_r9_pl5_f10 $V0 $PL --free-dz-mm 0.10 --free-lat-um 5' 'V0_r9_pl10_f10 $V0 $PL --free-dz-mm 0.10 --free-lat-um 10'; }
stageL() { pool 'V0_r9_pl5_f25_h0 $V0 $PL --free-dz-mm 0.25 --free-lat-um 5 --view-parity 0' 'V0_r9_pl5_f25_h1 $V0 $PL --free-dz-mm 0.25 --free-lat-um 5 --view-parity 1'; }
stageM() { pool 'V0_r9_pl10_f05 $V0 $PL --free-dz-mm 0.05 --free-lat-um 10' 'V0_r9_pl10_f10_h0 $V0 $PL --free-dz-mm 0.10 --free-lat-um 10 --view-parity 0'; }
stageN() { pool 'V0_r9_pl10_f10_h1 $V0 $PL --free-dz-mm 0.10 --free-lat-um 10 --view-parity 1'; }
BEST="$PL --free-dz-mm 0.10 --free-lat-um 5"
stageP() { pool 'V1_r9_best $V1 $BEST' 'V2_r9_best $V2 $BEST' 'V3_r9_best $V3 $BEST'; }
stageQ() { pool 'V0_r9_pl5_f05_it1000 $V0 $PL --free-dz-mm 0.05 --free-lat-um 5 --n-iter 1000'; }
stageR() { pool 'V0_r10_bg9 $V0 $BEST --bg-grid 9' 'V0_r10_bg17 $V0 $BEST --bg-grid 17' 'V3_r10_bg9 $V3 $BEST --bg-grid 9'; }
stageZ() { pool 'V1_final $V1 $BEST --bg-grid 17' 'V2_final $V2 $BEST --bg-grid 17' 'V3_final $V3 $BEST --bg-grid 17'; }
JT="--data $D --prev $R --out $R"
runj() {  # runj <gpu> <name> <args...>
  local g=$1 n=$2; shift 2
  if [ -f $R/$n/summary.json ]; then echo "SKIP $n"; return 0; fi
  CUDA_VISIBLE_DEVICES=$g python -u rod261113/recon_rod_joint.py $JT --run $n "$@" > $L/$n.log 2>&1
  local rc=$?
  if grep -q "CUDA error" $L/$n.log; then echo "FAIL $n (CUDA error)"; rm -f $R/$n/summary.json; return 1; fi
  echo "RUN $n rc=$rc $(tail -1 $L/$n.log)"; return $rc
}
stageJS() { runj ${FREE[0]} J4_smoke --smoke; }
stageJ4() { runj ${FREE[0]} J4_f10; }
stageW() { pool 'V0_r11_wls $V0 $BEST --wls'; }
stageJ5() { runj ${FREE[0]} J4_f05 --plane-dz-mm 0.05; }
stageC2() { pool 'V0_r12_cutL20 $V0 $BEST --bg-grid 17 --max-l-mm 20' 'V0_r12_cutL20_crop20 $V0 $BEST --bg-grid 17 --max-l-mm 20 --crop-px 20'; }
DC="$BEST --bg-grid 17"
stageDA() { pool 'V0_r13_dc1 $V0 $DC --drop-center-r 1' 'V0_r13_dc3 $V0 $DC --drop-center-r 3' 'V0_r13_dc6 $V0 $DC --drop-center-r 6'; }
stageDB() { pool 'V0_r13_dc2 $V0 $DC --drop-center-r 2' 'V0_r13_dc4 $V0 $DC --drop-center-r 4'; }
# split-half (checkerboard views) of the joint recon and of the single-volume V0 baseline, 4 cards in parallel
stageX() {
  local n=${#FREE[@]}
  runj ${FREE[0]} J4_f10_h0 --view-parity 0 &
  runj ${FREE[$((1 % n))]} J4_f10_h1 --view-parity 1 &
  run ${FREE[$((2 % n))]} V0_r10_bg17_h0 $V0 $DC --view-parity 0 &
  run ${FREE[$((3 % n))]} V0_r10_bg17_h1 $V0 $DC --view-parity 1 &
  wait
}
case "$1" in
  X) stageX ;;
  DA) stageDA ;;
  DB) stageDB ;;
  C2) stageC2 ;;
  J5) stageJ5 ;;
  W) stageW ;;
  JS) stageJS ;;
  J4) stageJ4 ;;
  Z) stageZ ;;
  R) stageR ;;
  Q) stageQ ;;
  P) stageP ;;
  M) stageM ;;
  N) stageN ;;
  L) stageL ;;
  K) stageK ;;
  J) stageJ ;;
  I) stageI ;;
  E) stageE ;;
  F) stageF ;;
  G) stageG ;;
  H) stageH ;;
  S) stageS ;;
  A) stageA ;;
  B) stageB ;;
  C) stageC ;;
  D) stageD ;;
  ALL) stageS && stageA && stageB ;;
esac
echo "STAGE $1 DONE $(date)"
