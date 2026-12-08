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
# 本番テストは 1 回だけ。既に結果ファイルがあれば空でも止める（再実行の条件は AGENT_RULES.md 7 章）。
if [ -e "${OUT}" ] && [ "${FORCE_RERUN:-0}" != "1" ]; then
  echo "[p3 final_test] ${OUT} already exists: heldout has been run before." >&2
  echo "  Re-running is allowed only under the rules in AGENT_RULES.md section 7." >&2
  echo "  If that applies, re-run with FORCE_RERUN=1 and record the reason in the report." >&2
  exit 1
fi
# 途中失敗で半端に追記されないよう、全チェックポイントの存在を先に確認する
for RUN_ID in "$@"; do
  if [ ! -f "checkpoints/${RUN_ID}/checkpoint.pt" ]; then
    echo "[p3 final_test] checkpoint not found: checkpoints/${RUN_ID}/checkpoint.pt" >&2
    exit 1
  fi
done
for RUN_ID in "$@"; do
  echo "=== [p3 final_test] ${RUN_ID} ===" >&2
  RES=$(python3 -m eval.eval_p3 --run_id "${RUN_ID}" --ckpt_dir "checkpoints/${RUN_ID}" --split heldout --max_samples 200)
  echo "${RES}" >> "${OUT}"
  echo "${RES}" | python3 -c "import json,sys; r=json.load(sys.stdin); print(r['run_id'], r['mode'], 'seed', r['seed'], {k: (v['combined_error'], v['llm_advantage']) for k, v in r['subsets'].items()})"
done
echo "-> ${OUT}" >&2
