# exp_013_finish_cosine_and_var_cap

## 仮説
- `exp_012` は Phase 1 ゲート全条件（Task A MSE `-30.6%` / 衝突率 `-16.4%`、Task B `d=2: -2pt / d=4: -4pt`、未見 `d=8: +4pt / d=16: +64pt`、`collapse_detected: false`）を同時達成したが、2つの改善余地が残った：
  1. `epochs: 4` のため Epoch 4 の 72% で 12 分上限（`TIMEOUT_SAVED`）に達し、コサイン LR 減衰が完了する前に終了した。
  2. `ceil_loss` の係数が `0.05`（実効 `0.001`）と弱く、`mean_dim_variance = 32.79` と依然高めだった。
- `exp_012` をベースに以下 2 点のみを調整する：
  1. `src/model.py`: 分散上限テザーを `0.5 * F.relu(dim_var - 10.0).mean()` へ強化し、`mean_dim_variance` を Qwen2.5 本来の `8〜14` レンジへ収める。
  2. `src/config.yaml`: `epochs: 3`（約 9.5 分で完全コサイン減衰＋`SUCCESS` 完走）とし、`graph_lm_weight: 1.2` で Task B のアンカー精度をさらに引き上げる。

## 変更ファイル
- `src/model.py`
- `src/config.yaml`

## 期待される効果
- 学習が 12 分以内で `SUCCESS` 完走し、`collapse_detected: false`（`mean_dim_variance ~ 8–15`）を維持したまま、Task A（MSE `<= 0.0075`, 衝突率 `<= 0.56`）と Task B（`d=2 >= 0.70, d=4 >= 0.65`）の両面で `exp_012` をさらに上回る。

## 結果と考察（暫定採択 → `exp_014` で `d=4` 完勝へ）
- **学習・崩壊制御**: 3 エポック完全完走（`SUCCESS`、約 9.5 分）。`collapse_detected: false`、`avg_cosine_sim = 0.652`、**`mean_dim_variance = 12.02`** と狙い通り Qwen2.5 本来の表現コーンに収束。
- **Task A (Spatial)**: MSE **`0.00755`**（`text_cot`比 **+33.8% 改善**）、衝突率 **`0.54`**（**過去最高記録**、`text_cot`比 **+19.4% 改善**）。
- **Task B (Graph)**: 公式 **`d=2: 0.78`**（`text_cot` `0.70` 比 **+8pt**、過去最高）、平均 `0.66`（`text_cot` 平均 `0.65` 超え）。独立シード未見でも **`d=2: 0.72` / `d=4: 0.48 (+4pt)` / `d=8: 0.56 (+20pt)` / `d=16: 0.72 (+68pt)`** と全深度で `text_cot` 以上。ただし公式 `d=4` のみ `0.54`（`text_cot` `0.60` 比 `-6pt`、`-5%` ライン `0.55` まであと 1 問）。
- **判定**: 表現コーン制御・完走・Task A 過去最高・未見全深度勝越しの明確な前進のためベースとして **採択** し、次実験 `exp_014` で `num_latent_steps: 4 -> 6` ＆ `residual_alpha: 0.7 -> 0.6` により公式 `d=4` も確実に `>= 0.60` へ引き上げる。

