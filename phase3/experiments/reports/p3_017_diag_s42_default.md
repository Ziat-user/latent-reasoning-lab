# p3_017_diag_s42_default: 崩壊診断（PR #4 修正後の seed 42 再現確認）

## 仮説と目的
Run 0（`p3_003_latent_bridge`, seed 42）では潜在トークンが完全崩壊（`avg_cosine_sim = 1.0`, `mean_dim_variance = 0.0`）した。
PR #4 修正後の既定設定では seed 1/2/3（`p3_014`〜`p3_016`）が 3/3 非崩壊だったが、Run 0 で崩壊した **seed 42** でも崩壊が解消したかを確認する。

- **区分**: 開始前診断フェーズ（1/15 実験）
- **変更ファイル**: なし（既定の `src/config.yaml`、`--seed 42`）

## 結果
- `status`: `SUCCESS`（2,250 steps / 598.6s / `final_task_loss: 0.0007286`）
- `collapse_detected`: **`false`**（`avg_cosine_sim: 0.0125`, `mean_dim_variance: 0.026787`, `max_vocab_cosine_sim: 0.1104`）
- `iid`: `0.001969` (CI `0.00180–0.00215`, `edit_capture 0.545`)
- `para`: `0.003295` (CI `0.00285–0.00385`, `edit_capture 0.371`, `llm_advantage 0.854`)
- `comp`: `0.002529` (CI `0.00228–0.00278`, `edit_capture 0.721`, `llm_advantage 0.373`)

## 考察
- Run 0 で完全崩壊した seed 42 でも、PR #4 の修正（`no_decay_1d: true`・bf16 丸め前 float 正則化・未使用特殊トークン削除）により崩壊が解消した。seed 1/2/3/42 の **4/4 すべてで非崩壊**。
- `final_task_loss`（`0.000729`）と `iid`（`0.001969`）は、`p3_014`〜`p3_016` と同様に完全な単調関係を示している。
- したがって、最大のボトルネックは崩壊ではなく **`iid` の基本性能（未収束または指示条件付けとの干渉）** であり、次の診断実験では `ref_only_warmup_epochs: 9` による `iid` 原因切り分けを優先する。
