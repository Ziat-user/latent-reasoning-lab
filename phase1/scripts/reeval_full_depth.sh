#!/usr/bin/env bash
# Phase 1 の公式評価を全深度 (d=2/4/8/16 各50件) でやり直す。
#
# 背景: eval/test_sets/test_graph.jsonl は深度順 (d2→d4→d8→d16 各50件) に並んでおり、
#       run_exp.sh の --max_samples 100 では先頭の d=2/4 しか評価されていなかった。
#
# 各チェックポイントは「それを学習したコミットの src/」で読み込む必要があるため、
# 対象コミットを一時ワークツリーへ展開し、公式 eval/eval.py を --max_samples 200 で実行する。
# あわせて生成上限を引き上げた診断評価 (scripts/diag_eval_long.py) も実行する。
#
# Usage (phase1/ で実行): bash scripts/reeval_full_depth.sh [CKPT_ROOT]
#   CKPT_ROOT: チェックポイントの置き場所 (既定: checkpoints)
# 出力: experiments/reeval_full_depth.jsonl (1行 = 1 run × 1 評価種別)
set -euo pipefail

PHASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CKPT_ROOT="$(cd "${1:-${PHASE_DIR}/checkpoints}" && pwd)"
OUT="${PHASE_DIR}/experiments/reeval_full_depth.jsonl"
LOG_DIR="${PHASE_DIR}/experiments/reeval_logs"
DIAG="${PHASE_DIR}/scripts/diag_eval_long.py"
mkdir -p "${LOG_DIR}"

# run_id と、その run のコードが残っているコミット（採択 run とベースラインのみ。却下 run は src がロールバック済み）
RUNS=(
  "exp_000_text_cot 394940f"
  "exp_001_coconut_vanilla 394940f"
  "exp_002_kvcache_batch_fulldata 874ab6d"
  "exp_003_scale_norm_drift_ctrl 6ae5768"
  "exp_004_aux_state_supervision 79ee838"
  "exp_008_hybrid_softvocab_and_steps 7e6edcd"
  "exp_012_clean_cone_and_full_anchor8 880bb2f"
  "exp_013_finish_cosine_and_var_cap a853b0c"
  "exp_015_depth_indexed_anchors 4020178"
)

TMP="$(mktemp -d)"
cleanup() {
  cd "${PHASE_DIR}"
  for wt in "${TMP}"/wt_*; do [ -d "${wt}" ] && chmod -R u+w "${wt}" && git worktree remove --force "${wt}" || true; done
  rm -rf "${TMP}"
}
trap cleanup EXIT

for entry in "${RUNS[@]}"; do
  read -r RUN_ID COMMIT <<< "${entry}"
  CKPT="${CKPT_ROOT}/${RUN_ID}"
  if [ ! -f "${CKPT}/checkpoint.pt" ]; then
    echo "[reeval] skip ${RUN_ID}: no checkpoint" >&2
    continue
  fi
  for KIND in official long256; do
    if [ -f "${OUT}" ] && grep -q "\"run_id\": \"${RUN_ID}\".*\"eval_kind\": \"${KIND}\"" "${OUT}"; then
      echo "[reeval] already done: ${RUN_ID} ${KIND}" >&2
      continue
    fi
    WT="${TMP}/wt_${COMMIT}"
    if [ ! -d "${WT}" ]; then
      git -C "${PHASE_DIR}" worktree add -q --detach "${WT}" "${COMMIT}"
      chmod -R u+w "${WT}/eval"
      cp "${PHASE_DIR}"/eval/test_sets/*.jsonl "${WT}/eval/test_sets/"
    fi
    echo "[reeval] $(date +%T) ${RUN_ID} @ ${COMMIT} (${KIND})" >&2
    START=$(date +%s)
    if [ "${KIND}" = "official" ]; then
      RES=$(cd "${WT}" && python3 -m eval.eval --run_id "${RUN_ID}" --ckpt_dir "${CKPT}" --max_samples 200 2> "${LOG_DIR}/${RUN_ID}.${KIND}.log")
    else
      RES=$(cd "${WT}" && python3 "${DIAG}" --min_tokens 256 --run_id "${RUN_ID}" --ckpt_dir "${CKPT}" --max_samples 200 2> "${LOG_DIR}/${RUN_ID}.${KIND}.log")
    fi
    ELAPSED=$(( $(date +%s) - START ))
    DIAG_INFO=$(tail -n 1 "${LOG_DIR}/${RUN_ID}.${KIND}.log" | grep '^{"min_tokens"' || echo 'null')
    python3 - "${RES}" "${KIND}" "${COMMIT}" "${ELAPSED}" "${DIAG_INFO}" >> "${OUT}" <<'EOF'
import json, sys
res = json.loads(sys.argv[1])
res["eval_kind"] = sys.argv[2]
res["code_commit"] = sys.argv[3]
res["eval_sec"] = int(sys.argv[4])
res["diag"] = json.loads(sys.argv[5])
print(json.dumps(res, ensure_ascii=False))
EOF
    echo "[reeval]   done in ${ELAPSED}s" >&2
  done
done
echo "[reeval] all done -> ${OUT}" >&2
