# Phase 3: 言語指示つきニュアンス転写

## 目的 / 仮説
Phase 2 の再検証で、ニュアンス転写そのものは LLM を経由しない小さな MLP の方が正確に解けることが分かった（`phase2/experiments/reports/p2_009-012_baselines_numeric_mlp.md`）。LLM を通す意味があるのは、**言語との統合**が要るときである。

Phase 3 では、お手本モーションに加えて**自然言語の編集指示**を与える。指示どおりにニュアンスを部分的に変えてから転写するタスクで、次の問いを検証する。

> 参照モーションを潜在ベクトルで LLM に渡し、LLM の中で言語指示と統合する方式（latent_bridge）は、
> LLM を使わない対照や LLM を指示のエンコーダとしてだけ使う対照よりも、
> **学習で見ていない言い回し・組み合わせの指示**に対して正確に汎化するか？

## ベンチマークタスク
- **入力**:
  - お手本モーション `ref_traj`（32×2）
  - 編集指示 `instruction`（例: "Make the start snappier. Also, flip the direction of the arc."）
  - 新しい始点・終点
- **出力**: 指示どおりに編集したニュアンスで、新しい始点・終点へ転写した軌道（32×2）
- **編集操作**: 5 系統 11 種類（溜め、加速のタイミング、オーバーシュート、横揺れ、カーブ）。各指示は 0〜2 個の操作を含む（0 個は「そのまま転写」）。
- **評価の分割**（各 200 件）:

| 分割 | 内容 | 何を測るか |
|---|---|---|
| `iid` | 学習と同じ言い回し・組み合わせ | 基本性能 |
| `para` | 学習で見ていない言い回し（各操作 8 通りのうち、学習 4・検証 2・本番 2 に分割） | 言い換えへの汎化 |
| `comp` | 学習で見ていない 2 系統の組み合わせ（検証と本番で別の組み合わせ） | 組み合わせへの汎化 |

- **指標**: 複合誤差（Phase 2 と同じ定義。位置 MSE + 10×速度 MSE + 0.1×DTW）とブートストラップ 95% 信頼区間。
- **参照値**:
  - `no_edit_error`: 指示を無視して元のニュアンスのまま転写した場合の誤差。
  - `edit_capture` = 1 − 誤差 / `no_edit_error`: 指示による変化をどれだけ再現できたか。
- **検証と本番の分離**:
  - `eval/val_sets/`: エージェントの実験ループで使う。
  - `eval/heldout/`: フェーズ終了時に人間が `scripts/final_test.sh` で 1 回だけ使う。

## 比較対照（Run 0 で全部計測する）
| mode | 参照モーション | 指示 | 役割 |
|---|---|---|---|
| `mlp_bow` | 運動学特徴 → MLP | 単語袋埋め込み（ゼロから学習） | LLM なし対照 |
| `mlp_frozen_lm` | 運動学特徴 → MLP | 凍結した Qwen の平均プーリング埋め込み | LLM を指示エンコーダとしてだけ使う対照 |
| `text_bridge` | 粗いキャプション（テキスト） | LLM へ | テキスト経由の対照 |
| `latent_bridge` | Perceiver → 潜在 16 トークン | LLM へ | **提案手法**（Phase 2 p2_006 構成） |

- 全モードで、デコーダと運動学特徴は共通。
- `text_bridge` も latent_bridge と同じ読み出し（K ステップ思考と全トークン平均）を使う。Phase 2 では最終トークンだけを読み出しており、テキスト側が不利だったため。
- 学習予算は、全モードとも上限 45 分の中で収束するまで。MLP 系は 200 エポック（約 5〜10 分で収束）、LLM 系は 36 エポック（約 40 分）。値は `scripts/check_budget.py` で固定し、`run_exp.sh` が学習前に検査する。
  - Run 0 と開始前の準備（`p3_000`〜`p3_024`）は旧予算（12 分、LLM 系 9 エポック）で測った。PR #7 の上限実験（`p3_025`・`p3_026`）で、LLM 系の `iid` の壁が主に学習ステップ数であることが分かったため、ゲート閾値は変えずに予算だけを改定した。

## 立ち上げ手順 (WSL2)
```bash
cd phase3                           # 以下のパスはすべて phase3/ 基準
source ../.venv/bin/activate        # 直下の共有 venv
bash scripts/setup_data.sh          # データ生成 & eval/ の読み取り専用ロック
bash scripts/run_run0.sh            # Run 0: 4 つの対照をすべて計測（約 40 分）
```
Run 0 が完了したら、コーディングエージェントを `phase3/` をカレントにして起動し、`AGENT_RULES.md` に従って自律ループを開始する。

自律ループの前に、対照を 3 seed で測り直し、3 seed 平均の基準スナップショット（`experiments/baseline_errors.json`）を固定する（Issue #3）。
```bash
bash scripts/run_controls.sh 5      # mlp_bow / mlp_frozen_lm / text_bridge を seed 1/2/3 で（p3_005〜p3_013）
```

フェーズ終了時は、人間が本番テストを 1 回だけ実行する（再実行の条件は `AGENT_RULES.md` 7 章）。3 seed 対照を先に、最終候補（3 seed）を後に並べる。
```bash
bash scripts/final_test.sh \
  p3_005_mlp_bow_s1 p3_006_mlp_bow_s2 p3_007_mlp_bow_s3 \
  p3_008_mlp_frozen_lm_s1 p3_009_mlp_frozen_lm_s2 p3_010_mlp_frozen_lm_s3 \
  p3_011_text_bridge_s1 p3_012_text_bridge_s2 p3_013_text_bridge_s3 \
  <最終候補 3 seed の run_id ...>
```
