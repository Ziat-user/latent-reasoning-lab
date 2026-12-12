#!/usr/bin/env bash
# 対照（mlp_bow / mlp_frozen_lm / text_bridge）を 3 seed で計測し、
# LLM なし対照 2 種（各 3 seed）の平均から experiments/baseline_errors.json を固定する。
#   共通部品（デコーダ、運動学特徴、損失、学習ループ）を変えたら、これで対照を測り直す。
#   学習予算は scripts/check_budget.py の固定値（MLP 系 200 エポック、LLM 系 36 エポック、上限 45 分）。
# Usage: bash scripts/run_controls.sh <開始番号> [mlp_epochs] [llm_epochs]
#   例: bash scripts/run_controls.sh 5   -> p3_005_mlp_bow_s1 ... p3_013_text_bridge_s3
set -uo pipefail
cd "$(dirname "$0")/.."

if ! [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  echo "Usage: bash scripts/run_controls.sh <start_number> [mlp_epochs] [llm_epochs]"
  exit 1
fi
NUM=$((10#$1))
MLP_EPOCHS="${2:-200}"
LLM_EPOCHS="${3:-36}"

FAILED=()
NO_LLM_IDS=()

is_recorded_success() {
  local id="$1"
  python3 - "${id}" <<'PY'
import json, sys
from pathlib import Path
target = sys.argv[1]
path = Path("experiments/registry.jsonl")
if not path.exists():
    sys.exit(1)
for line in path.open(encoding="utf-8"):
    try:
        rec = json.loads(line)
    except Exception:
        continue
    if rec.get("run_id") == target and rec.get("status") == "SUCCESS":
        sys.exit(0)
sys.exit(1)
PY
}

write_baseline_snapshot() {
  python3 - "$@" <<'PY'
import datetime, json, sys
from pathlib import Path

run_ids = sys.argv[1:]
reg_path = Path("experiments/registry.jsonl")
latest_ok = {}
if reg_path.exists():
    for line in reg_path.open(encoding="utf-8"):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        rid = rec.get("run_id")
        if rid in run_ids and rec.get("status") == "SUCCESS":
            latest_ok[rid] = rec

missing = [rid for rid in run_ids if rid not in latest_ok]
if missing:
    print(f"[controls] baseline_errors.json not updated (missing SUCCESS runs: {missing})", file=sys.stderr)
    sys.exit(1)

subsets = ["iid", "para", "comp"]
by_mode = {}
for rid in run_ids:
    rec = latest_ok[rid]
    mode = rec["mode"]
    by_mode.setdefault(mode, []).append(rec)

per_mode_mean = {}
for mode, recs in sorted(by_mode.items()):
    per_mode_mean[mode] = {
        "run_ids": [r["run_id"] for r in recs],
        "seeds": [r.get("seed") for r in recs],
    }
    for s in subsets:
        vals = [float(r["subsets"][s]["combined_error"]) for r in recs]
        per_mode_mean[mode][s] = round(sum(vals) / len(vals), 7)

best_no_llm = {
    s: min(per_mode_mean[m][s] for m in per_mode_mean)
    for s in subsets
}
snapshot = {
    "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "per_mode_mean": per_mode_mean,
    "best_no_llm_error": best_no_llm,
}
out_path = Path("experiments/baseline_errors.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"[controls] wrote {out_path}: {best_no_llm}")
PY
}

run() {
  local id="$1"; shift
  if is_recorded_success "${id}"; then
    echo "[controls] already recorded (SUCCESS): ${id}"
    return 0
  fi
  if ! bash scripts/run_exp.sh "${id}" "$@"; then
    echo "[controls] FAILED: ${id}" >&2
    FAILED+=("${id}")
    return 1
  fi
}

# 1) LLM なし対照 2 種を 3 seed ずつ計測
for MODE in mlp_bow mlp_frozen_lm; do
  for SEED in 1 2 3; do
    ID=$(printf "p3_%03d_%s_s%d" "${NUM}" "${MODE}" "${SEED}")
    NO_LLM_IDS+=("${ID}")
    run "${ID}" --mode "${MODE}" --epochs "${MLP_EPOCHS}" --seed "${SEED}" || true
    NUM=$((NUM + 1))
  done
done

# 2) 3 seed 平均から基準スナップショットを更新し、後続の text_bridge にも同じ分母を使う
write_baseline_snapshot "${NO_LLM_IDS[@]}" || true

# 3) text_bridge を 3 seed 計測
for SEED in 1 2 3; do
  ID=$(printf "p3_%03d_text_bridge_s%d" "${NUM}" "${SEED}")
  run "${ID}" --mode text_bridge --epochs "${LLM_EPOCHS}" --seed "${SEED}" || true
  NUM=$((NUM + 1))
done

if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "[controls] finished with failures (${#FAILED[@]}): ${FAILED[*]}" >&2
  echo "  Re-run the same command to retry only failed runs." >&2
  exit 1
fi
echo "[controls] all done"
