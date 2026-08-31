#!/bin/bash
# 使用 MCTS 搜索最优电路架构（每层宽度与层数），再训练
# 用法: ./run_mcts.sh [truthtable_name] [num_iterations] [mcts_sims] [mcts_rollout_iters]
# 示例: ./run_mcts.sh example       # 对 example 做 MCTS + 5000 次迭代训练
#       ./run_mcts.sh ex10 3000 15 300

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[ -f .venv/bin/activate ] && source .venv/bin/activate

NAME="${1:-example}"
ITER="${2:-5000}"
MCTS_SIMS="${3:-20}"
MCTS_ROLLOUT="${4:-400}"

mkdir -p log output

python -u experiments/main.py \
  --use_mcts \
  --mcts_simulations "$MCTS_SIMS" \
  --mcts_rollout_iters "$MCTS_ROLLOUT" \
  --num_iterations "$ITER" \
  --eval_freq 100 \
  --truthtable_file "${NAME}.txt" \
  --log_tb True \
  --batch_size 10 \
  --save_acc_threshold True \
  --descent_tau True \
  2>&1 | tee "log/mcts_${NAME}_$(date +%y%m%d_%H%M).log"
