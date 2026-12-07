# exp_011_sweetspot_anchor8_var015

## 仮説
- `exp_008` / `exp_009` / `exp_010` の3実験の比較から、全指標のスイートスポットが明確に絞り込まれた：
  - `exp_008`（`lr=5e-5, aux_graph=0.3, aux_spatial=10/50`）: Task A ベスト（`MSE=0.00683, col=0.55`, `cos_sim=0.241`）
  - `exp_009`（同安定設定＋`hybrid_graph_anchor`）: Task B 劇的突破（`d=2: 0.72, d=4: 0.82`）だが `variance_reg=0.005` 不足で崩壊（`cos_sim=0.971`）＆ `anchor_max_hops=4` で未見 `d=8` のみ低下
  - `exp_010`（`anchor_max_hops=8`＋強正則化）: 崩壊解消（`cos_sim=0.280`）＆未見 `d=8: 0.60, d=16: 0.64` 回復だが、`lr=6e-5`＋`aux_graph=0.5`＋`variance_reg=0.03` が強すぎて LM 生成が不安定化
- `exp_008` の安定設定（`lr=5.0e-5`, `aux_graph_weight=0.3`, `aux_spatial_mse=10.0`, `aux_spatial_col=50.0`）を完全維持したまま、以下の 2 変数のみをスイートスポットへ設定する：
  1. **`hybrid_graph_anchor: true` ＆ `anchor_max_hops: 8`**（`src/train.py`, `src/config.yaml`, `epochs: 3` で12分以内完走）
  2. **穏健な崩壊防止正則化 `variance_reg_weight: 0.015`, `cos_sim_margin: 0.50`**（`src/model.py`, `src/config.yaml` — `0.005` の崩壊と `0.03` の生成不安定化の中間点）

## 変更ファイル
- `src/model.py`
- `src/train.py`
- `src/config.yaml`

## 期待される効果
- `collapse_detected: false`（`avg_cosine_sim ~ 0.35–0.65`）を安定維持。
- Task A（MSE `<= 0.0075`, 衝突率 `<= 0.58`）および Task B（`d=2 >= 0.70, d=4 >= 0.72`, 未見 `d=8 >= 0.60`）の両方で `text_cot` ベースラインを大きく上回り、Phase 1 ゲート条件を全面クリアする。

## 結果と考察（棄却・ロールバック）
- **崩壊**: `collapse_detected: false`（`avg_cosine_sim = 0.6685`）を達成。
- **スコア**: Task A `MSE 0.00788 / 衝突率 0.62`、Task B `d=2: 0.62, d=4: 0.54` と、`exp_009`（`0.72 / 0.82`）から大きく後退。
- **原因特定（横断分析）**: `exp_002`（`mean_dim_variance = 7.6`, Task A col `0.55`）・`exp_009`（`mean_dim_variance = 5.2`, Task B `0.72/0.82`）と対照的に、`cos_margin <= 0.50` の反発ペナルティが `mean_dim_variance` を `31.6〜62.5` へ膨張させ、Qwen2.5 本来の最終層表現コーンを壊していた。
- **判定**: 総合スコア後退のため **棄却** し `src/` を `exp_008` へロールバック。次実験 `exp_012` で `cos_sim_margin = 0.72`＋分散上限テザー（`dim_var <= 12.0`）により Qwen2.5 の表現コーンを守りつつ崩壊を防ぎ、サンプル別タスク均衡 LM ロス（`spatial_lm_weight = 1.5`）で両タスクを同時に最適化する。

