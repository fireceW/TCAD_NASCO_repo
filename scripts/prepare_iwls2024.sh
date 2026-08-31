#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${IWLS2024_REPO_URL:-https://github.com/alanminko/iwls2024-ls-contest.git}"
CACHE_DIR="${IWLS2024_CACHE_DIR:-.cache/iwls2024-ls-contest}"
TRUTH_DIR="${IWLS2024_TRUTH_DIR:-truthtable}"

if [ ! -d "${CACHE_DIR}/.git" ]; then
  mkdir -p "$(dirname "${CACHE_DIR}")"
  git clone "${REPO_URL}" "${CACHE_DIR}"
fi

mkdir -p "${TRUTH_DIR}"
linked=0
for source_path in "${CACHE_DIR}"/benchmarks/ex??.truth; do
  name="${source_path##*/}"
  target_path="${TRUTH_DIR}/${name}"
  if [ ! -e "${target_path}" ]; then
    relative_source=$(realpath --relative-to="${TRUTH_DIR}" "${source_path}")
    ln -s "${relative_source}" "${target_path}"
    linked=$((linked + 1))
  fi
done

count=$(find "${TRUTH_DIR}" -maxdepth 1 -name 'ex??.truth' | wc -l)
if [ "${count}" -ne 100 ]; then
  echo "Expected 100 IWLS2024 truth tables, found ${count}" >&2
  exit 1
fi

echo "IWLS2024 ready: ${count} truth tables (${linked} new links)"
