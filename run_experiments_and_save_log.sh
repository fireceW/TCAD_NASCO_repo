#!/bin/bash
# 运行模型对比 + NASCO-Fixed vs NASCO-Search；所有 log 写入 log/run_<TS>/
set -e
cd "$(dirname "$0")"
ROOT="$PWD"
PY="${ROOT}/.venv/bin/python"

# 若已设置 LOG_SESSION（如 nohup 时指定），则用该目录；否则新建 log/run_<TS>
if [ -n "${LOG_SESSION}" ]; then
  SESSION="${LOG_SESSION}"
else
  TS=$(date +%Y%m%d_%H%M%S)
  SESSION="${ROOT}/log/run_${TS}"
fi
mkdir -p "$SESSION"
echo "本次 log 统一目录: $SESSION"

echo "========== 1. 架构对比 (nasco / nasco_rnn / nasco_transformer) =========="
"$PY" -u run_model_comparison.py \
  --log-dir "$SESSION" \
  --benchmarks ex20 ex21 ex31 ex37 ex22 \
  --iters 25000 --eval-freq 100 --timeout 10000 \
  --parallel --gpu-memory-threshold 4000 \
  --quiet 2>&1 | tee "${SESSION}/arch_comparison.run.log"
echo "架构对比主控台 log: ${SESSION}/arch_comparison.run.log"

echo ""
echo "========== 2. NASCO-Fixed vs NASCO-Search 对比 =========="
"$PY" -u run_nasco_ablation.py \
  --log-dir "$SESSION" \
  --benchmarks ex20 ex21 ex31 ex37 ex22 \
  --iters 25000 --eval-freq 100 \
  --parallel --quiet 2>&1 | tee "${SESSION}/nasco_ablation.run.log"
echo "NASCO 消融实验主控台 log: ${SESSION}/nasco_ablation.run.log"

echo ""
echo "全部完成. 本次所有 log 在: $SESSION"
echo "  - ${SESSION}/arch_comparison_<run_id>/  各任务 .log、summary.txt、results.csv"
echo "  - ${SESSION}/nasco_ablation_<run_id>/  同上"
echo "  - ${SESSION}/arch_comparison.run.log  与  ${SESSION}/nasco_ablation.run.log  主控台"
