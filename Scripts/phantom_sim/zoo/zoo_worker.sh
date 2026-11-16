#!/bin/bash
# Zoo queue worker. usage: zoo_worker.sh <gpu index> <queue dir> [<queue dir> ...]
# Claims <queue>/*.json (atomic mv to <queue>/running/), runs phantom_sim.zoo.run_zoo, moves the item to
# done/ or failed/. Queues are tried in the order given (put the big-memory queue first on 80 GB cards).
# Stops on <first queue>/STOP, or after IDLE_EXIT seconds without work (default: never).
# Run from sina_workspace_fast with the conda env active (zoo_interactive.sh / zoo_batch.bsub do that).
set -uo pipefail
g=$1; shift
QS=("$@")
CACHE=${ZOO_CACHE:-zoo_cache}
OUT=${ZOO_OUT:-phantom_sim_results/zoo}
IDLE_EXIT=${IDLE_EXIT:-0}
idle=0
mkdir -p logs/zoo
for q in "${QS[@]}"; do mkdir -p "$q/running" "$q/done" "$q/failed"; done
while [ ! -e "${QS[0]}/STOP" ]; do
  f=""
  for q in "${QS[@]}"; do
    for c in $(ls "$q"/*.json 2>/dev/null | sort); do
      b=$(basename "$c" .json)
      if mv "$c" "$q/running/$b.json" 2>/dev/null; then f="$q/running/$b.json"; Q=$q; break 2; fi
    done
  done
  if [ -z "$f" ]; then
    sleep 20; idle=$((idle + 20))
    if [ "$IDLE_EXIT" -gt 0 ] && [ "$idle" -ge "$IDLE_EXIT" ]; then echo "[$(hostname) gpu $g] idle exit"; exit 0; fi
    continue
  fi
  idle=0
  echo "[$(hostname) gpu $g] $(date +%H:%M:%S) start $b"
  # ASTRA does not raise on GPU out-of-memory: it prints "CUDA error" / "Error performing sub-FP" and returns
  # zeros, which silently ruins the run (zoo round 2, 2026-10-07). Treat any such line as a failure.
  if CUDA_VISIBLE_DEVICES=$g python -u -m phantom_sim.zoo.run_zoo --item "$f" --cache "$CACHE" --out "$OUT" \
      > "logs/zoo/$b.log" 2>&1 && ! grep -q -E "CUDA error|Error performing|Failed to allocate" "logs/zoo/$b.log"; then
    mv "$f" "$Q/done/"; echo "[$(hostname) gpu $g] $(date +%H:%M:%S) done $b"
  else
    mv "$f" "$Q/failed/"; echo "[$(hostname) gpu $g] $(date +%H:%M:%S) FAILED $b (logs/zoo/$b.log)"
  fi
done
echo "[$(hostname) gpu $g] STOP"
