#!/bin/bash
# 新建本次会话目录，所有 log 写入该目录，然后运行模型对比 + NASCO 消融实验
set -e
cd "$(dirname "$0")"
ROOT="$PWD"
TS=$(date +%Y%m%d_%H%M%S)
SESSION="${ROOT}/log/run_${TS}"
mkdir -p "$SESSION"
export LOG_SESSION="$SESSION"
echo "=============================================="
echo "本次 log 统一目录: $SESSION"
echo "=============================================="
exec bash run_experiments_and_save_log.sh 2>&1 | tee "${SESSION}/master.log"
