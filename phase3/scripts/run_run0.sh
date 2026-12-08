#!/usr/bin/env bash
# Run 0: 全対照のベースライン計測（LLM なし対照を先に記録し、LLM 系 run の llm_advantage の基準にする）
#   MLP 系は 1 エポックが数秒なので、同じ 12 分予算内で収束させるためエポック数を増やす。
# Usage: bash scripts/run_run0.sh [mlp_epochs] [llm_epochs]
set -euo pipefail
cd "$(dirname "$0")/.."

MLP_EPOCHS="${1:-200}"
LLM_EPOCHS="${2:-9}"

run() {
  local id="$1"; shift
  if grep -q "\"run_id\": \"${id}\"" experiments/registry.jsonl 2>/dev/null; then
    echo "[run0] already recorded: ${id}"
    return
  fi
  bash scripts/run_exp.sh "${id}" "$@"
}

run p3_000_mlp_bow        --mode mlp_bow       --epochs "${MLP_EPOCHS}"
run p3_001_mlp_frozen_lm  --mode mlp_frozen_lm --epochs "${MLP_EPOCHS}"
run p3_002_text_bridge    --mode text_bridge   --epochs "${LLM_EPOCHS}"
run p3_003_latent_bridge  --mode latent_bridge --epochs "${LLM_EPOCHS}"
echo "[run0] all done"
