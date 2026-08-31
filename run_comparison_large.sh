#!/bin/bash
# 较大规模真值表上的对比实验：baseline vs MCTS
# 选用 ex20(9in,9out), ex28(7in,10out), ex04(10in,1out), ex12(9in,1out), ex23(12in,12out)
# 超时适当加大；迭代数 25000；MCTS rollout 用 2500 以增强 reward 区分度
cd "$(dirname "$0")"
# 多 GPU 时加 --parallel 可并行跑多个 workload；用 --gpus 0,1,2,3 指定或自动检测空闲 GPU
python -u run_comparison.py \
  --benchmarks ex20 ex28 ex04 ex12 ex23 \
  --iters 25000 \
  --eval-freq 100 \
  --mcts-sims 14 \
  --mcts-rollout 2500 \
  --timeout-baseline 7200 \
  --timeout-mcts 9000 \
  --parallel \
  "$@"
