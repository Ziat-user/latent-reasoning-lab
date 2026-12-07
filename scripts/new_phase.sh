#!/usr/bin/env bash
# 新しいフェーズの雛形を phaseN/ に作る。
# Usage: bash scripts/new_phase.sh <N> "<フェーズ名（日本語可）>"
#   例: bash scripts/new_phase.sh 3 "マルチモーダル潜在推論"
# 作成後: phaseN/ の README.md・AGENT_RULES.md を書き、src/ eval/ data/ scripts/ を実装し、
#         直下 README.md のフェーズ表に 1 行追加する。
set -euo pipefail

cd "$(dirname "$0")/.."

N="${1:-}"
NAME="${2:-}"
if ! [[ "${N}" =~ ^[0-9]+$ ]] || [ -z "${NAME}" ]; then
  echo "Usage: bash scripts/new_phase.sh <N> \"<phase name>\""
  exit 1
fi

DIR="phase${N}"
if [ -e "${DIR}" ]; then
  echo "${DIR}/ already exists"
  exit 1
fi

mkdir -p "${DIR}"/{src,data,eval/test_sets,experiments/reports,scripts}
touch "${DIR}/src/__init__.py" "${DIR}/eval/test_sets/.gitkeep" \
      "${DIR}/experiments/reports/.gitkeep" "${DIR}/experiments/registry.jsonl"

cat > "${DIR}/README.md" <<EOF
# Phase ${N}: ${NAME}

## 目的 / 仮説
TODO

## ベンチマークタスク
TODO

## 立ち上げ手順 (WSL2)
\`\`\`bash
cd ${DIR}                           # 以下のパスはすべて ${DIR}/ 基準
source ../.venv/bin/activate        # 直下の共有 venv
bash scripts/setup_data.sh          # データ生成 & eval/ の読み取り専用ロック
bash scripts/run_exp.sh p${N}_000_baseline   # Run 0
\`\`\`
Run 0 が完了したら、コーディングエージェントを \`${DIR}/\` をカレントにして起動し、\`AGENT_RULES.md\` に従って自律ループを開始する。
EOF

cat > "${DIR}/AGENT_RULES.md" <<EOF
# AGENT_RULES.md — 自律研究エージェント憲法 (Phase ${N}: ${NAME})

作業ディレクトリは常に \`${DIR}/\`。他フェーズのディレクトリには触れない。
run_id は \`p${N}_NNN_<短い説明>\` の形式とする。

TODO: 前フェーズの AGENT_RULES.md を参考に、禁止事項・ゲート条件・ループ手順を書く。
EOF

# エージェント設定は直近のフェーズから引き継ぐ
PREV=$(ls -d phase*/ 2>/dev/null | tr -d '/' | grep -v "^${DIR}\$" | sort -V | tail -1 || true)
for f in .claude/settings.json CLAUDE.md .gemini/settings.json; do
  if [ -n "${PREV}" ] && [ -f "${PREV}/${f}" ]; then
    mkdir -p "$(dirname "${DIR}/${f}")"
    cp "${PREV}/${f}" "${DIR}/${f}"
    echo "[new_phase] ${f} copied from ${PREV}/"
  fi
done

echo "[new_phase] Created ${DIR}/"
echo "  next: write ${DIR}/README.md, ${DIR}/AGENT_RULES.md, implement src/ eval/ data/ scripts/,"
echo "        and add a row to the phase table in README.md"
