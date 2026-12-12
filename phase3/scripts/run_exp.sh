#!/usr/bin/env bash
# 1 実験 = 学習 + 検証セット (eval/val_sets: iid/para/comp 各 200 件) での評価 + registry への追記
set -euo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/run_exp.sh <run_id> [--mode latent_bridge|text_bridge|mlp_bow|mlp_frozen_lm] [--epochs N] [--seed S]"
  exit 1
fi

RUN_ID="$1"
shift || true

python3 scripts/check_budget.py "$@"

echo "=== [p3 run_exp] Starting ${RUN_ID} ==="
python3 -m src.train --run_id "${RUN_ID}" "$@"

RESULT_JSON=$(python3 -m eval.eval_p3 --run_id "${RUN_ID}" --ckpt_dir "checkpoints/${RUN_ID}" --split val --max_samples 200)

mkdir -p experiments
echo "${RESULT_JSON}" >> experiments/registry.jsonl

echo "=== [p3 run_exp] Evaluation Result ==="
echo "${RESULT_JSON}" | python3 -m json.tool
