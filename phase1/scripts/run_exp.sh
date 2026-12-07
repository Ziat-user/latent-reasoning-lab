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
# --max_samples 200: test_graph.jsonl は深度順 (d2/d4/d8/d16 各50件) のため、100 だと d=8/16 が評価されない。
#   2026-12 以前の registry.jsonl は 100 (d=2/4 のみ)。全深度での再評価は experiments/reeval_full_depth.jsonl を参照。
RESULT_JSON=$(python3 -m eval.eval --run_id "${RUN_ID}" --ckpt_dir "checkpoints/${RUN_ID}" --max_samples 200)

mkdir -p experiments
echo "${RESULT_JSON}" >> experiments/registry.jsonl

echo "=== [run_exp] Evaluation Result ==="
echo "${RESULT_JSON}" | python3 -m json.tool
