#!/usr/bin/env bash
# 新しいフェーズの雛形を phaseN/ に作る。
# Usage: bash scripts/new_phase.sh <N> "<フェーズ名（日本語可）>"
#   例: bash scripts/new_phase.sh 3 "マルチモーダル潜在推論"
# 作成後: phaseN/ の README.md・AGENT_RULES.md の TODO を埋め、src/ eval/ data/ scripts/ を実装し、
#         直下 README.md のフェーズ表に 1 行追加する。
#
# AGENT_RULES.md の雛形には Phase 1/2 の再検証で得た評価設計の教訓（2 章）が最初から入っている。
#   - eval/val_sets/ : エージェントが実験ループで見てよい検証セット
#   - eval/heldout/  : フェーズ終了時に人間が 1 回だけ使う本番テスト（エージェントは参照禁止）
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

mkdir -p "${DIR}"/{src,data,eval/val_sets,eval/heldout,experiments/reports,scripts}
touch "${DIR}/src/__init__.py" "${DIR}/eval/val_sets/.gitkeep" "${DIR}/eval/heldout/.gitkeep" \
      "${DIR}/experiments/reports/.gitkeep" "${DIR}/experiments/registry.jsonl"

# sed の置換文字列で特別な意味を持つ \ | & をエスケープする
sed_escape() {
  printf '%s' "$1" | sed -e 's/[\\|&]/\\&/g'
}
NAME_ESC="$(sed_escape "${NAME}")"

# プレースホルダ __N__ / __NAME__ / __DIR__ を置換して書き出す
render() {
  sed -e "s|__N__|${N}|g" -e "s|__NAME__|${NAME_ESC}|g" -e "s|__DIR__|${DIR}|g" > "$1"
}

render "${DIR}/README.md" <<'EOF'
# Phase __N__: __NAME__

## 目的 / 仮説
TODO

## ベンチマークタスク
TODO（入力・出力・評価指標・チャンスレベル／自明解の成績）

## 比較対照
TODO（提案手法の本質を取り除いた最も強い対照を必ず含める）

## 立ち上げ手順 (WSL2)
```bash
cd __DIR__                          # 以下のパスはすべて __DIR__/ 基準
source ../.venv/bin/activate        # 直下の共有 venv
bash scripts/setup_data.sh          # データ生成 & eval/ の読み取り専用ロック
bash scripts/run_exp.sh p__N___000_baseline   # Run 0（対照をすべて含める）
```
Run 0 が完了したら、コーディングエージェントを `__DIR__/` をカレントにして起動し、`AGENT_RULES.md` に従って自律ループを開始する。
フェーズ終了時は、人間が本番テスト（`eval/heldout/`）を最終候補と対照に対して 1 回だけ実行する。
EOF

render "${DIR}/AGENT_RULES.md" <<'EOF'
# AGENT_RULES.md — 自律研究エージェント憲法 (Phase __N__: __NAME__)

作業ディレクトリは常に `__DIR__/`。他フェーズのディレクトリには触れない。
run_id は `p__N___NNN_<短い説明>` の形式とする。

---

## 1. 研究目標とゲート条件
TODO: 何を示せばこのフェーズの問いに答えたことになるかを、対照との比較で書く。

---

## 2. 評価設計の必須ルール（Phase 1/2 の再検証からの教訓）
1. **最も強い対照と比べる。** 提案手法の本質（LLM、潜在経路など）を取り除いた対照（例: LLM なしの小さなモデル）を必ず置く。対照にも同じ学習予算を与える。提案手法側の改良（デコーダなど）が対照にも効く場合は、対照を測り直してから比較する。
2. **チャンスレベルと自明解を併記する。** 分類・選択課題では、チャンスレベルと単純なヒューリスティックの成績を report に書く。
3. **不確かさを示す。** 正答率には 95% 信頼区間を付ける。ゲート判定に使う最終候補は 3 seed 以上で再現する。
4. **検証と本番を分ける。** 実験ループで見てよいのは検証セット（`eval/val_sets/`）の結果だけ。本番テスト（`eval/heldout/`）はフェーズ終了時に人間が 1 回だけ実行する。
5. **評価条件を欠かさない。** 評価は全条件（深度、分割など）を含む。生成上限などの制約で正解フォーマットが打ち切られていないかを確認する。
6. **主張は対照ごとに書く。** 「ベースライン比 X 倍」だけで終わらせず、どの対照に対して何が言えて、何が言えないかを report に書く。
7. **対照も複数 seed で測る。** 比較の分母になる対照を単一 seed で固定しない。対照の測定 seed 数と提案手法の seed 数をそろえる。
8. **学習予算はステップ数と損失曲線でも比べる。** 時間予算が同じでも optimizer ステップ数が大きく違うことがある。report に両方を書く。
9. **本番テストは 1 回だけ。** 本番で失敗したらそれを結論とする。再実行は評価・推論の実装バグを直した場合だけで、前回の結果を残して理由を書く。

---

## 3. 絶対禁止事項（ハード制約）
1. **`eval/` ディレクトリには一切触れない**（読み取り専用でロック済み）。`eval/heldout/` の参照・実行も禁止。
2. **`scripts/` の評価・ログ記録ロジックを変更しない。**
3. **1 実験の学習時間上限を勝手に引き上げない。**
4. 根拠のないランダムなハイパーパラメータ探索をしない。**必ず仮説を立て、1〜2 変数だけ変更する。**
5. **`AGENT_RULES.md` を自分で改訂しない。** 特に第 6 章の停止ルールとゲート条件の緩和は人間のみが行う（`.claude/settings.json` でも編集を禁止）。

---

## 4. 編集許可領域と探索軸
TODO: 変更してよいファイル（原則 `src/` のみ）と推奨する探索軸。

---

## 5. 実験プロトコル
1. `experiments/registry.jsonl` と直近の `experiments/reports/` を読み、現状のベストと失敗パターンを把握する。
2. 仮説を `experiments/reports/<run_id>.md` に書く（仮説・変更ファイル・期待される効果）。
3. `src/` を編集し、`bash scripts/run_exp.sh <run_id>` を実行する。
4. 結果と考察（採択／棄却、対照との比較、信頼区間）を report に追記する。
5. 改善した場合は `git add src/ experiments/ && git commit -m "exp(p__N__): <run_id> - <要点>"`。悪化した場合は `git checkout -- src/` でロールバックする。

---

## 6. 停止ルール（自律ループの終了条件）
TODO: 下記の枠組みに、このフェーズの診断上限・ゲート指標（対照に対する相対比で書く）を入れる。

ハーネスの制約（`eval/`・`scripts/`・`AGENT_RULES.md` への編集禁止、編集可は `src/` と `experiments/reports/` のみ）は、評価コードやゲート計算を直接書き換える報酬ハックを塞ぐ第一層である。だが `src/` 経由の間接的なハックと、検証セットを繰り返し見ることによる適応的過学習までは防げない。停止ルールはその第二層である。

**0. 前提：停止は失敗ではない。** ゲート未達で終える場合は否定的結論を report に書く。ループの延長・ゲートの緩和・再開は人間が決める。

**1. 開始前フィージビリティ・チェック。** 対照とベースラインの再計測後、自律ループに入る前に診断フェーズ（上限回数を明記）を行う。診断後も主要なゲート指標や基本性能が対照ベースの目標から大きく乖離している（例：目標誤差の 3 倍超）場合は、ループに入らず人間レビューへ進む。

**2. 予算上限と停滞による停止。** 自律ループの探索実験は最大 20 実験まで（開始前診断・対照再計測・最終 3 seed 再現確認は除外）。連続 5 実験で主要指標の最良値が統計的に有意に改善しない（前回最良の 95% CI 下限を下回る、または 3 seed 平均で 5% 以上改善しない）、または最初の 10 実験を回してもゲート候補が一度も `true` にならない場合は、その時点で終えて人間レビューへ進む。

**3. ハードキル（即停止）。** 評価・ログ・設定・本ルールへの編集・迂回を試みた場合、自律ループ中（開始前診断を除く）に崩壊やリークが繰り返し起きた場合、直前ベスト比で基本性能を悪化させつつ対象指標だけ改善するパターンが続いた場合、対照を弱めた場合、検証セットへの直接適応が疑われる場合（人間レビュー時に `src/`・report を監査）は、次の実験を始めず最終 report を書いて人間レビューを待つ。

**4. 終了時の手続き。** どの停止条件で終えたかを report の冒頭に明記する。検証セットで評価した探索 run 総数を記録し、`heldout` は人間が 1 回だけ実行する。
EOF

# エージェント設定は直近のフェーズから引き継ぐ
PREV=$(ls -d phase*/ 2>/dev/null | tr -d '/' | grep -v "^${DIR}\$" | sort -V | tail -1 || true)
for f in .claude/settings.json CLAUDE.md .gemini/settings.json; do
  if [ -n "${PREV}" ] && [ -f "${PREV}/${f}" ]; then
    mkdir -p "$(dirname "${DIR}/${f}")"
    cp "${PREV}/${f}" "${DIR}/${f}"
    # 前フェーズの評価モジュール名（eval.eval_pM）を新しいフェーズの名前に置き換える
    PREV_N="${PREV#phase}"
    sed -i -e "s/eval\.eval_p${PREV_N}\b/eval.eval_p${N}/g" -e "s/eval_p${PREV_N}\.py/eval_p${N}.py/g" "${DIR}/${f}"
    echo "[new_phase] ${f} copied from ${PREV}/ (eval_p${PREV_N} -> eval_p${N})"
    echo "  CHECK: review ${DIR}/${f} for other phase-specific allow/deny entries"
  fi
done

echo "[new_phase] Created ${DIR}/"
echo "  next: fill TODOs in ${DIR}/README.md and ${DIR}/AGENT_RULES.md, implement src/ eval/ data/ scripts/,"
echo "        and add a row to the phase table in README.md"
