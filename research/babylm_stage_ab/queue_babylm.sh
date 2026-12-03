#!/bin/bash
# usage: scripts/queue_babylm.sh <gpu> <arch>:<lr>[:<seed>] ...   sweep (env TAG, EXTRA: name suffix, extra args), one job after another on one GPU
GPU=$1; shift
cd "$(dirname "$0")/.." || exit 1
for JOB in "$@"; do
  IFS=: read -r ARCH LR SEED <<< "$JOB"; SEED=${SEED:-1337}
  OUT=outputs/babylm/${ARCH}30m${TAG}-lr${LR}-s${SEED}
  mkdir -p "$OUT"
  echo "$(date +%F_%T) start $OUT gpu$GPU" >> outputs/babylm/queue_gpu$GPU.log
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python scripts/train_babylm.py --arch "$ARCH" --lr "$LR" --seed "$SEED" \
    --out_dir "$OUT" --wandb $EXTRA > "$OUT/stdout.log" 2>&1
  echo "$(date +%F_%T) end $OUT rc=$?" >> outputs/babylm/queue_gpu$GPU.log
done
