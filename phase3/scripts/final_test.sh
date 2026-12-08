#!/usr/bin/env bash
# 【人間専用】フェーズ終了時に本番テスト (eval/heldout) を 1 回だけ実行する。エージェントは実行禁止。
#   最終候補（3 seed）と、対照（LLM なし 2 種・text_bridge）の全チェックポイントを渡すこと。
#   LLM なし対照を先に渡すと、後続の LLM 系 run に llm_advantage が付く。
# Usage: bash scripts/final_test.sh <run_id> [<run_id> ...]
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/final_test.sh <run_id> [<run_id> ...]"
  exit 1
fi

OUT=experiments/heldout_results.jsonl
for RUN_ID in "$@"; do
  echo "=== [p3 final_test] ${RUN_ID} ===" >&2
  RES=$(python3 -m eval.eval_p3 --run_id "${RUN_ID}" --ckpt_dir "checkpoints/${RUN_ID}" --split heldout --max_samples 200)
  echo "${RES}" >> "${OUT}"
  echo "${RES}" | python3 -c "import json,sys; r=json.load(sys.stdin); print(r['run_id'], r['mode'], 'seed', r['seed'], {k: (v['combined_error'], v['llm_advantage']) for k, v in r['subsets'].items()})"
done
echo "-> ${OUT}" >&2
