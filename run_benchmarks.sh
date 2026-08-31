#!/bin/bash
# 使用 NASCO.zip 中的真值表运行实验
# 用法: ./run_benchmarks.sh [ex00|ex01|...|ex99|all] [num_iterations]
# 示例: ./run_benchmarks.sh ex10        # 只跑 ex10，默认 5000 次迭代
#       ./run_benchmarks.sh ex00 2000   # 跑 ex00，2000 次迭代
#       ./run_benchmarks.sh all         # 按顺序跑 ex00-ex99（每个 5000 次）

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[ -f .venv/bin/activate ] && source .venv/bin/activate

mkdir -p log output

TARGET="${1:-ex10}"
ITER="${2:-5000}"
EVAL_FREQ=100
BATCH_SIZE=10

run_one() {
  local name="$1"
  if [ ! -f "truthtable/${name}.truth" ]; then
    echo "Skip ${name}: truthtable/${name}.truth not found"
    return
  fi
  echo "===== Running ${name} (iterations=${ITER}) ====="
  python -u experiments/main.py \
    --num_iterations "$ITER" \
    --eval_freq "$EVAL_FREQ" \
    --truthtable_file "${name}.txt" \
    --log_tb True \
    --batch_size "$BATCH_SIZE" \
    --save_acc_threshold True \
    --descent_tau True \
    2>&1 | tee "log/run_${name}_$(date +%y%m%d_%H%M).log"
}

if [ "$TARGET" = "all" ]; then
  for i in $(seq -w 0 99); do
    run_one "ex${i}"
  done
else
  run_one "$TARGET"
fi
