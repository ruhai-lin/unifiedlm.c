#!/bin/bash
# usage: research/eval_chain.sh <gpu> <run dir> ...   wait for each run to finish, then run the post-hoc evaluations on its final checkpoint
GPU=$1; shift
cd "$(dirname "$0")/.." || exit 1
for RUN in "$@"; do
  until [ -f "$RUN/result.json" ]; do sleep 120; done
  CK=$(ls $RUN/ckpt_*.pt | sort | tail -1)
  { CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python research/eval_posthoc.py $CK --windows 32 --A 16,32,64,128,256,512
    CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python research/eval_access.py $CK --windows 16
    CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python research/eval_long.py $CK; } > $RUN/eval.log 2>&1
done
