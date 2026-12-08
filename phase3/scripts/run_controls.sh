#!/usr/bin/env bash
# 対照（mlp_bow / mlp_frozen_lm / text_bridge）を 3 seed で計測する。
#   llm_advantage の分母（LLM なし対照の最小誤差）とゲートを、単一 seed ではなく 3 seed の対照で固定するため。
#   共通部品（デコーダ、運動学特徴、損失、学習ループ）を変えたら、これで対照を測り直す。
#   学習予算は Run 0 と同じ（MLP 系 200 エポック、LLM 系 9 エポック）。
# Usage: bash scripts/run_controls.sh <開始番号> [mlp_epochs] [llm_epochs]
#   例: bash scripts/run_controls.sh 5   -> p3_005_mlp_bow_s1 ... p3_013_text_bridge_s3
set -euo pipefail
cd "$(dirname "$0")/.."

if ! [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  echo "Usage: bash scripts/run_controls.sh <start_number> [mlp_epochs] [llm_epochs]"
  exit 1
fi
NUM=$((10#$1))
MLP_EPOCHS="${2:-200}"
LLM_EPOCHS="${3:-9}"

run() {
  local id="$1"; shift
  if grep -q "\"run_id\": \"${id}\"" experiments/registry.jsonl 2>/dev/null; then
    echo "[controls] already recorded: ${id}"
    return
  fi
  bash scripts/run_exp.sh "${id}" "$@"
}

# LLM なし対照を先に記録し、text_bridge の llm_advantage の基準にする
for MODE in mlp_bow mlp_frozen_lm text_bridge; do
  if [ "${MODE}" = "text_bridge" ]; then EPOCHS="${LLM_EPOCHS}"; else EPOCHS="${MLP_EPOCHS}"; fi
  for SEED in 1 2 3; do
    ID=$(printf "p3_%03d_%s_s%d" "${NUM}" "${MODE}" "${SEED}")
    run "${ID}" --mode "${MODE}" --epochs "${EPOCHS}" --seed "${SEED}"
    NUM=$((NUM + 1))
  done
done
echo "[controls] all done"
