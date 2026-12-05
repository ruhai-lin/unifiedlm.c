#!/bin/bash
# usage: research/queue.sh <gpu> "<train.py args>" ["<train.py args>" ...]   one job after another on one GPU
GPU=$1; shift
cd "$(dirname "$0")/.." || exit 1
mkdir -p outputs/research
for ARGS in "$@"; do
  echo "$(date +%F_%T) start gpu$GPU: $ARGS" >> outputs/research/queue_gpu$GPU.log
  CUDA_VISIBLE_DEVICES=$GPU ${PY:-.venv/bin/python} research/train.py $ARGS > /dev/null 2>> outputs/research/queue_gpu$GPU.err
  echo "$(date +%F_%T) end gpu$GPU rc=$?: $ARGS" >> outputs/research/queue_gpu$GPU.log
done
