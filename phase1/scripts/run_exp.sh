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

# -m で実行する（`python3 eval/eval.py` だと `import eval.*` が eval.py 自身に解決されて失敗する）
RESULT_JSON=$(python3 -m eval.eval --run_id "${RUN_ID}" --ckpt_dir "checkpoints/${RUN_ID}" --max_samples 100)

mkdir -p experiments
echo "${RESULT_JSON}" >> experiments/registry.jsonl

echo "=== [run_exp] Evaluation Result ==="
echo "${RESULT_JSON}" | python3 -m json.tool
