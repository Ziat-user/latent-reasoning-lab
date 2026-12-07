#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash scripts/run_exp.sh <run_id> [--mode text_bridge|text_numeric_bridge|latent_bridge|mlp_direct] [--epochs N]"
  exit 1
fi

RUN_ID="$1"
shift || true

echo "=== [p2 run_exp] Starting ${RUN_ID} ==="
python3 -m src.train --run_id "${RUN_ID}" "$@"

RESULT_JSON=$(python3 eval/eval_p2.py --run_id "${RUN_ID}" --ckpt_dir "checkpoints/${RUN_ID}" --max_samples 200)

mkdir -p experiments
echo "${RESULT_JSON}" >> experiments/registry.jsonl

echo "=== [p2 run_exp] Evaluation Result ==="
echo "${RESULT_JSON}" | python3 -m json.tool
