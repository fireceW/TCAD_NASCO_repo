#!/usr/bin/env bash
set -euo pipefail

if [ -f .venv/bin/activate ]; then
  . .venv/bin/activate
fi

TRUTH_TABLE="${1:-example}"
NUM_ITERATIONS="${2:-5000}"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p log output

python -u experiments/main.py \
  --num_iterations "${NUM_ITERATIONS}" \
  --eval_freq 100 \
  --truthtable_file "${TRUTH_TABLE}.txt" \
  --log_tb true \
  --batch_size 10 \
  --save_acc_threshold true \
  --descent_tau true \
  2>&1 | tee "log/${TRUTH_TABLE}_$(date +%Y%m%d_%H%M%S).log"
