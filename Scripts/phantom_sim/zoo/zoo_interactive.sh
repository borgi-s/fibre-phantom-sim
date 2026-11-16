#!/bin/bash
# Run INSIDE an interactive A100 session (gpua100i, shared cards): start PER_GPU workers on every card with at
# least MIN_FREE_GB free memory, all pulling the normal queue. Usage (on login2, in tmux):
#   bsub -q gpua100i -app amperesh -gpu "num=2:mode=shared" -n 8 -R "span[hosts=1]" -Is -J zoo \
#        bash phantom_sim/zoo/zoo_interactive.sh
set -uo pipefail
B=/dtu/3d-imaging-center/projects/2024_DANFIX_148_Renner/analysis
cd $B/sina_workspace_fast
export XDG_CACHE_HOME=/tmp/${USER}_xdg CUDA_CACHE_PATH=/tmp/${USER}_cudacache MPLCONFIGDIR=/tmp/${USER}_mpl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
mkdir -p "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" logs
source /dtu/3d-imaging-center/projects/2022_QIM_PMP/analysis/miniconda3/etc/profile.d/conda.sh
conda activate $B/envs/pleno_v100_min
MIN_FREE_GB=${MIN_FREE_GB:-18}
PER_GPU=${PER_GPU:-2}
echo "Node $(hostname) $(date)"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
GPUS=$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits |
       awk -F', ' -v m=$MIN_FREE_GB '($2-$3)/1024 >= m {print $1}')
echo "cards with >= ${MIN_FREE_GB} GB free: $GPUS"
[ -z "$GPUS" ] && { echo "NO FREE CARD"; exit 1; }
for g in $GPUS; do
  for i in $(seq 1 $PER_GPU); do bash phantom_sim/zoo/zoo_worker.sh $g zoo_queue & sleep 60; done
done
wait
echo "ZOO INTERACTIVE EXIT $(date)"
