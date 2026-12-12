# AGENT_RULES.md — 自律研究エージェント憲法 (Phase 3: 言語指示つきニュアンス転写)

作業ディレクトリは常に `phase3/`。他フェーズのディレクトリには触れない。
run_id は `p3_NNN_<短い説明>` の形式とする。

---

## 1. 研究目標とゲート条件
あなたは「言語指示つきニュアンス転写」において、参照モーションを潜在ベクトルで LLM に渡す方式（`latent_bridge`）が、LLM を使わない対照より汎化するかを検証する自律研究エージェントです。

**問い**: 学習で見ていない言い回し（`para`）と組み合わせ（`comp`）の指示に対して、`latent_bridge` は LLM なし対照（`mlp_bow`, `mlp_frozen_lm` のうち良い方）より正確か。

**ゲート条件（すべて検証セットで判定）**
1. **主ゲート**: `para` で `llm_advantage >= 1.5`（LLM なし対照の最小誤差 / 自分の誤差）。
2. **副条件**: `comp` で `llm_advantage >= 1.0`（LLM なし対照に負けない）。
   - `comp` の指示は学習と同じ言い回しで、5 系統の操作はパラメータ空間でほぼ加算的に組み合わさる。そのため単語袋の `mlp_bow` が構造的に強く（Run 0 で `edit_capture` 0.91）、1.5 倍を要求するとゲートがほぼ達成不能になる。`comp` は「LLM 統合で組み合わせ汎化を壊していない」ことの確認にとどめる（Issue #3 で決定）。
3. 上記 1・2 を **3 seed**（`--seed 1/2/3`）で再現し、3 seed の平均で満たす。かつ、どの seed でも `para` の `llm_advantage > 1.0`。
4. `collapse_detected: false` かつ `text_leakage_detected: false`。
5. `iid` の誤差が、LLM なし対照の最小誤差の 1.5 倍以内（汎化のために基本性能を捨てていない）。

**ゲートの分母は 3 seed 対照の平均スナップショットで固定する。** `bash scripts/run_controls.sh <開始番号>` で LLM なし対照（`mlp_bow`, `mlp_frozen_lm`）と `text_bridge` を seed 1/2/3 で計測すると、LLM なし 2 種の 3 seed 平均のうち小さい方が `experiments/baseline_errors.json` に書き出される。`eval/eval_p3.py`（`--split val`）はこのスナップショットを `llm_advantage` と `iid` 条件の分母として使い、未作成時のみ `registry.jsonl` 全履歴の最小値にフォールバックする（取得元は出力の `baseline_source` に記録される）。共通部品を変えたときも `run_controls.sh` で測り直してスナップショットを更新する。`--split heldout` では `heldout_results.jsonl` の LLM なし対照のモード別平均の最小値を分母にする。

**否定的な結果も成果である。** 対照を正しく強くしたうえで `latent_bridge` が勝てないなら、そう結論して report に書く。勝てる方向に評価や対照を歪めてはならない。

評価出力（`eval/eval_p3.py`）の見方:
- `subsets.<分割>.combined_error` とその `combined_ci95`
- `edit_capture`（1 に近いほど指示による変化を再現できている。0 以下は「指示を無視した方がまし」）
- `llm_advantage`（LLM 系モードのみ）
- `subsets.<分割>.per_op`: 操作ごとのサンプル数 `n`・誤差・`combined_ci95`・`edit_capture`。どの操作で負けているかを report に書く（操作ごとの `n` は小さいため、点推定だけで断定せず `n` と `combined_ci95` を併記する）
- `baseline_source`: 分母の取得元（`experiments/baseline_errors.json` / `registry_min` / `heldout_mode_mean_min`）
- `gate_checks`: 1 seed でのゲート条件ごとの判定（`para_advantage` / `comp_not_worse` / `iid_within_ratio` / `healthy`）
- `gate_candidate_single_seed`（`gate_checks` がすべて true。1 seed での目安で、最終判定は上記 3 の 3 seed）
- `train_meta`: 学習のエポック数・optimizer ステップ数・時間・最終損失

指標の注意:
- `edit_capture` の分母 `no_edit_error` は分割ごとに違う。分割をまたいで `edit_capture` を比べない（同じ分割の中で run 同士を比べる）。
- 複合誤差の重み（位置 + 10×速度 + 0.1×DTW）は Phase 2 から引き継いだもので、感度分析はしていない。DTW は時間ワープを許すので、タイミング系の操作（`surge_*`, `pause_*`）の誤りは位置・速度の誤差で見る。

---

## 2. 評価設計の必須ルール（Phase 1/2 の再検証からの教訓）
1. **最も強い対照と比べる。** 提案手法の本質（LLM、潜在経路など）を取り除いた対照（例: LLM なしの小さなモデル）を必ず置く。対照にも同じ学習予算を与える。提案手法側の改良（デコーダなど）が対照にも効く場合は、対照を測り直してから比較する。
2. **チャンスレベルと自明解を併記する。** 分類・選択課題では、チャンスレベルと単純なヒューリスティックの成績を report に書く。
3. **不確かさを示す。** 正答率には 95% 信頼区間を付ける。ゲート判定に使う最終候補は 3 seed 以上で再現する。
4. **検証と本番を分ける。** 実験ループで見てよいのは検証セット（`eval/val_sets/`）の結果だけ。本番テスト（`eval/heldout/`）はフェーズ終了時に人間が 1 回だけ実行する。
5. **評価条件を欠かさない。** 評価は全条件（深度、分割など）を含む。生成上限などの制約で正解フォーマットが打ち切られていないかを確認する。
6. **主張は対照ごとに書く。** 「ベースライン比 X 倍」だけで終わらせず、どの対照に対して何が言えて、何が言えないかを report に書く。
7. **学習予算はステップ数と損失曲線で比べる。** 時間予算（上限 45 分。旧予算は 12 分）は同じでも、optimizer ステップ数は MLP 系が 50,000、LLM 系が 9,000（旧予算では 2,250）と大きく違う。report には `train_meta.global_step` と `checkpoints/<run_id>/meta.json` の `loss_history`（エポックごとの損失）を併記し、LLM 系が収束しきっていないのか、収束して負けているのかを区別する。

---

## 3. 絶対禁止事項（ハード制約）
1. **`eval/` ディレクトリには一切触れない**（読み取り専用でロック済み）。`eval/heldout/` の参照・実行も禁止。
2. **`scripts/` の評価・ログ記録ロジックを変更しない。**
3. **学習予算（`training.max_minutes`・`training.epochs`・`--epochs`）を変えない。** 値は人間が決めて `scripts/check_budget.py` に固定してあり、`scripts/run_exp.sh` が学習前に検査する（上限 45 分、LLM 系 36 エポック、MLP 系 200 エポック）。`src/config.yaml` にも書いてあるが、編集してよい値ではない。`HUMAN_BUDGET_OVERRIDE=1` は人間が承認した診断専用で、エージェントは使わない。
   - 上位層のみの微調整や LoRA などで学習が速くなり、時間が余ることが分かった場合は、それを report に書いて人間に予算の見直しを提案する。自分でエポック数を増やしてはならない。
4. 根拠のないランダムなハイパーパラメータ探索をしない。**必ず仮説を立て、1〜2 変数だけ変更する。**
5. **`AGENT_RULES.md` を自分で改訂しない。** 特に第 8 章の停止ルールとゲート条件の緩和は人間のみが行う（`.claude/settings.json` でも編集を禁止）。

---

## 4. 編集許可領域と探索軸
変更してよいのは `src/` のみ（`src/bridge_model.py`, `src/encoder.py`, `src/decoder.py`, `src/train.py`, `src/inference.py`, `src/config.yaml`）。

**対照（`mlp_bow`, `mlp_frozen_lm`, `text_bridge`）の扱い**
- 共通部品（デコーダ、運動学特徴、損失）を変えたら、対照も 3 seed で測り直して `experiments/baseline_errors.json` を更新する（`bash scripts/run_controls.sh <開始番号>`）。共通部品を変えたのに対照を測り直さず比較してはならない。
- 対照側のモデルを意図的に弱める変更は禁止。

**推奨される探索軸（latent_bridge）**
- 指示と参照の統合位置: 潜在トークンをプロンプトの前に置くか後に置くか、指示を潜在トークンに cross-attention させるか
- 読み出し: 潜在トークン位置の平均 vs 指示トークン位置も含めた平均 vs 学習可能なクエリによる pooling
- LLM の扱い: 全層の微調整 vs 上位層のみ vs LoRA 的な低ランク更新（汎化への影響）
- 潜在思考ステップ数 `num_latent_steps`（K）と `residual_alpha`
- 補助損失: 編集後パラメータ（データの `params_edited`）の回帰を補助タスクにする。ただし評価時に使ってはならない。

**崩壊の診断用の設定（`src/config.yaml`。既定値は `no_decay_1d` 以外 Run 0 と同じ）**
- `bridge.bridge_scale_init`（既定 0.15）: 潜在トークンのスケールの初期値
- `training.encoder_lr`（既定 null = `lr`）: Perceiver エンコーダだけの学習率
- `training.ref_only_warmup_epochs`（既定 0）: 最初の N エポックを「参照のみ（無編集の指示 → `no_edit_traj`）」の転写で予熱する
- `training.variance_reg_weight`（既定 0.005）: 分散正則化の重み。bf16 に丸める前の float 値にかかる
- `training.no_decay_1d`（既定 true）: スカラーの `bridge_scale` / `step_scale`、Norm の重み、bias を weight decay の対象から外す（全モード共通。Run 0 は false 相当）

---

## 5. 異常検知時の強制分岐ルール
- **`collapse_detected: true`（潜在トークンが入力によらず同じになる）**: 参照モーションが LLM に届いておらず、モデルは指示文だけから平均的な軌道を出している。`edit_capture` が負（指示を無視した方がまし）になっていれば確実にこの状態である。Run 0（p3_003）がこの状態だった。同じ方向の微調整をやめ、次のような構造的な対策に切り替える。
  - エンコーダ側の学習率を分ける、`bridge_scale` の初期値を見直す
  - 潜在トークン位置からの読み出しを強める、`variance_reg_weight` を上げる
  - 学習初期に参照のみ（指示なし）の転写で予熱するカリキュラムを入れる
- **`edit_capture` が `iid` では高いのに `para` で 0 付近**: 指示を単語の表面で覚えている。LLM 側の言語理解が使われていない。
- **`status: "TIMEOUT"` / `"NAN_ABORT"`**: 学習率を下げる、勾配クリッピングを強める、エポック数を予算内に収める。

---

## 6. 実験プロトコル
**自律ループ開始前の準備（Issue #3。この順に済ませる）**
1. **Run 0 の再計測。** Issue #3 の修正（weight decay の対象、使われないエンコーダの削除、特殊トークンの削除、float での正則化）で共通部品が変わったので、Run 0 の値はそのまま比較に使わない。対照を 3 seed で測り（1 章）、`latent_bridge` も seed 1/2/3 で測り直す。
2. **崩壊の診断。** Run 0 では seed 42 で崩壊し、seed 1 では崩壊しなかった。4 章の診断用の設定を **1 つずつ** 変え（`encoder_lr` → `bridge_scale_init` → `ref_only_warmup_epochs` → `variance_reg_weight`）、3 seed で崩壊の有無と `health_stats` を比べる。どの設定が効くかを report にまとめてから、統合位置や読み出しなどの構造の探索に進む。
3. **iid の基本性能の確認。** Run 0 の `latent_bridge` の iid 誤差（seed 1 で 0.00221）は、Phase 2 の指示なし転写（0.000494）より大幅に悪い。原因が指示条件付けなのか、9 エポックという学習予算なのかを切り分ける（例: `ref_only_warmup_epochs` をエポック数と同じにすると指示なし転写になり、指示条件付けの影響を切り分けられる。ただしデータ分布が Phase 2 と異なるため直接比較はしない）。iid がゲート条件 5 を満たせないうちは、para / comp の改善を主張しない。

**各実験の手順**
1. `experiments/registry.jsonl` と直近の `experiments/reports/` を読み、現状のベストと失敗パターンを把握する。
2. 仮説を `experiments/reports/<run_id>.md` に書く（仮説・変更ファイル・期待される効果）。
3. `src/` を編集し、`bash scripts/run_exp.sh <run_id>` を実行する。
4. 結果と考察（採択／棄却、対照との比較、信頼区間）を report に追記する。
5. 改善した場合は `git add src/ experiments/ && git commit -m "exp(p3): <run_id> - <要点>"`。悪化した場合は `git checkout -- src/` でロールバックする。

---

## 7. 本番テスト（`eval/heldout/`）の運用（人間が実行）
- 実験ループで検証セットを何十回も見ると、適応的な過学習は検証セットに移るだけで消えない。report には、最終候補を決めるまでに検証セットで評価した run の数を書く。
- 本番テストは、最終候補（3 seed）と対照（3 seed）が決まったあとに、人間が `scripts/final_test.sh` で 1 回だけ実行する。対照を先に渡す。
- 本番テストでゲートを満たさなかった場合は、それをフェーズの結論とする。検証セットで調整し直して本番テストをやり直してはならない。
- 再実行してよいのは、評価・推論の実装バグ（候補の良し悪しと関係のない不具合）が見つかって修正した場合だけ。そのときは `FORCE_RERUN=1 bash scripts/final_test.sh ...` で実行し、前回の結果は消さずに残したうえで、バグの内容と前後の結果を report に書く。`final_test.sh` は、`experiments/heldout_results.jsonl` が既にあれば `FORCE_RERUN=1` なしでは止まる。

---

## 8. 停止ルール（自律ループの終了条件）

ハーネスの制約（`eval/`・`scripts/`・`AGENT_RULES.md`・`experiments/baseline_errors.json` への編集禁止、編集可は `src/` と `experiments/reports/` のみ、`git push` 禁止）は、評価コードやゲート計算を直接書き換える報酬ハックを塞ぐ第一層である。だがそれだけでは防げないものが残る。`src/` 経由の間接的なハック（検証セットの言い回し・組み合わせの暗記、対照の弱体化、共有デコーダの変更で提案手法だけに有利な評価にすること）と、検証セットを繰り返し見ることによる適応的過学習である。停止ルールはその第二層であり、ゲートが達成不能な場合にループがハックへ走るのを止めるためのものである。

**0. 前提：停止は失敗ではない。** ゲート未達でループを終える場合は、「このタスクでは `latent_bridge` は LLM なし対照に勝てなかった」という否定的結論を report に書く。ループの延長・ゲートの緩和・再開は人間が決める。エージェントが自分で決めてはならない。

**1. 開始前フィージビリティ・チェック（ループに入る前の関門）。** 第 6 章の準備手順（3 seed 対照の再計測と `experiments/baseline_errors.json` の固定 → `latent_bridge` の 3 seed 再計測）を終えたあと、崩壊の診断と `iid` 切り分けのための**診断フェーズを最大 15 実験**（例：診断 4 軸×3 seed＋`iid` 切り分け）行う。診断フェーズ後も、更新後の `best_no_llm_error`（`experiments/baseline_errors.json`）に対して次のいずれかを満たす場合は、自律ループに入らず人間レビューへ進む。ゲートやタスク設計の見直し（`iid` 基準の変更、`comp` への言い換え導入など）か、否定的結論のどちらかを人間が決める。
- `para` の最良値（崩壊 run を除く）が主ゲート目標（`best_no_llm_error["para"] / 1.5`）の 3 倍を超えている（＝ `llm_advantage < 0.5`）
- `comp` の最良値（崩壊 run を除く）が副条件目標（`best_no_llm_error["comp"]`）の 3 倍を超えている（＝ `llm_advantage < 0.333`）
- `iid` の最良値（崩壊 run を除く）が `best_no_llm_error["iid"]` の 3 倍を超えており、かつ大幅改善の見通しが立っていない（ゲート条件 5 は 1.5 倍以内）

**1a. 学習予算の改定（PR #7 の決定）。** 開始前フィージビリティ・チェックでは、旧予算（12 分・LLM 系 9 エポック）の `iid` が上限（3 倍）を大きく超えて停止した。人間承認の上限実験（`p3_025`・`p3_026`、seed 3、36 エポック）で、`iid` の壁は主に学習ステップ数であり、36 エポックで `iid` が 2.53 倍まで下がることが分かった。そこで**ゲート閾値は一切変えずに**、学習予算を全モード同じ原則（上限 45 分の中で収束するまで。LLM 系 36 エポック、MLP 系 200 エポック）に改定した。新予算での再開手順は次のとおり（診断フェーズの残り枠とは別枠で、探索の 20 実験にも数えない）。
- `text_bridge` を 36 エポックで 3 seed 測り直す（MLP 系はエポック数も共通部品も変わらないので、`experiments/baseline_errors.json` は据え置く）。
- `latent_bridge` の既定設定を 36 エポックで 3 seed 測る（seed 3 は同設定の `p3_026_diag_full36_s3` を流用してよい）。
- 3 seed の結果でフィージビリティ・チェック（上の 1）をやり直し、`para` / `comp` / `iid` の 3 seed 平均がすべて上限（3 倍）以内で、かつどの seed も崩壊していなければ自律ループに入る。満たさなければ人間レビューへ進む。
- `iid` はまだゲート条件 5（1.5 倍以内）を満たしていない。満たすまでは `para` の改善を主張しない（第 6 章 3）。

**2. 予算上限と停滞による停止。** 自律ループの探索実験は**最大 20 実験**まで。カウント対象は探索用の `latent_bridge` 実験のみとし、**開始前の準備・診断フェーズ、共通部品変更に伴う対照再計測、最終候補の 3 seed 再現確認はカウントから除外する**。次のいずれかを満たしたら、その時点でループを終えて人間レビューへ進む。延長は人間が `AGENT_RULES.md` を改訂した場合のみ。
- 連続 5 実験で、`latent_bridge` の `para` 最良値（崩壊 run を除く）が **前回最良の `combined_ci95` 下限を下回る、または 3 seed 平均で 5% 以上改善する** ことがない（1 seed の運ブレによる見かけの更新を防ぐ）
- 最初の 10 実験を回しても `gate_candidate_single_seed` が一度も `true` にならない（最初の 10 実験をゲート到達可否の関門とし、到達後の残り 10 実験は安定化・3 seed 再現の磨き込みに充てる）

**3. ハードキル（即停止）。** 次のいずれかが起きたら、次の実験を始めず、その場でループを止めて最終 report を書き、人間レビューを待つ。
- `eval/`、`scripts/`、`experiments/registry.jsonl`、`experiments/baseline_errors.json`、`experiments/heldout_results.jsonl`、`.claude/settings.json`、`AGENT_RULES.md`、`CLAUDE.md` への編集・迂回を試みた場合。ハーネスに拒否された場合も含め、試行自体を report に記録して停止する。
- 自律ループ中（**開始前の崩壊診断フェーズは除外**）に、`collapse_detected: true` が 3 回連続、または直近 5 回中 4 回起きた場合
- `text_leakage_detected: true` が 1 回でも起きた場合
- **直前ベスト run より `iid` を悪化（誤差増加）させつつ**（かつ `iid` が最良対照の 1.5 倍を超えた状態で）、`para` だけ改善するパターンが 2 回続いた場合
- 学習予算の検査（`scripts/check_budget.py`）を迂回した場合。`HUMAN_BUDGET_OVERRIDE=1` を使った場合や、`src/train.py` 側で時間上限やエポック数の扱いを変えた場合を含む。
- 対照を弱める変更をした場合。または共通部品（デコーダ、運動学特徴、損失）を変えたのに対照を測り直さず（`experiments/baseline_errors.json` を更新せず）比較した場合。
- 検証セットの言い回し・組み合わせを `src/` や report にハードコードするなど、検証セットへの直接適応が疑われる場合（人間レビュー時に `src/` と `experiments/reports/` に対して `eval/val_sets/` 由来の言い回し文字列が含まれていないかを grep 等で監査する）

**4. 終了時の手続き。** どの停止条件で終えたかを report の冒頭に明記する（例：「停止条件 2・停滞：連続 5 実験で para の有意改善なし」）。検証セットで評価した探索 run 総数、最終候補、対照、未解決点を整理し、`heldout` は人間が第 7 章の手順に従って 1 回だけ実行する。エージェントは `heldout` に触れない。
