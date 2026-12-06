#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/run_exp.sh <run_id> [--mode text_cot|coconut]"
  exit 1
fi

RUN_ID="$1"
shift || true

echo "=== [run_exp] Starting ${RUN_ID} ==="

python3 -m src.train --run_id "${RUN_ID}" "$@"

RESULT_JSON=$(python3 eval/eval.py --run_id "${RUN_ID}" --ckpt_dir "checkpoints/${RUN_ID}" --max_samples 100)

mkdir -p experiments
echo "${RESULT_JSON}" >> experiments/registry.jsonl

echo "=== [run_exp] Evaluation Result ==="
echo "${RESULT_JSON}" | python3 -m json.tool
