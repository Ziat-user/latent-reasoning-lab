#!/usr/bin/env bash
# Phase 2 の対照ベースラインを追加計測する（phase2/ で実行）。
#   p2_009_text_bridge_rerun   : 粗いキャプション版を「現行コード（p2_002 以降の改良デコーダ）」で再計測
#   p2_010_text_numeric_bridge : ref_traj の座標 32 点を数値テキストで LLM に渡す（言語経由の上限）
#   p2_011_mlp_direct          : LLM を使わず正規化特徴 -> MLP -> 同じデコーダ
#   p2_012_mlp_direct_long     : 同上をエポック数だけ増やす（LLM 版と同じ 12 分予算内）
# 学習予算は既存 run と同じ（max_minutes 12）。数値テキスト版はコサイン減衰を完走させるため
# 事前計測したステップ時間からエポック数を決めて引数で渡す。
#
# Usage: bash scripts/run_baselines.sh <numeric_epochs> <mlp_long_epochs>
set -euo pipefail
cd "$(dirname "$0")/.."

NUM_EPOCHS="${1:?numeric epochs}"
MLP_LONG_EPOCHS="${2:?mlp long epochs}"

run() {
  local id="$1"; shift
  if grep -q "\"run_id\": \"${id}\"" experiments/registry.jsonl 2>/dev/null; then
    echo "[baselines] already recorded: ${id}"
    return
  fi
  bash scripts/run_exp.sh "${id}" "$@"
}

run p2_009_text_bridge_rerun --mode text_bridge
run p2_010_text_numeric_bridge --mode text_numeric_bridge --epochs "${NUM_EPOCHS}"
run p2_011_mlp_direct --mode mlp_direct
run p2_012_mlp_direct_long --mode mlp_direct --epochs "${MLP_LONG_EPOCHS}"
echo "[baselines] all done"
