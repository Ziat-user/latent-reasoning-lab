# exp_010_hybrid_anchor8_anticollapse

## 仮説
- `exp_009` はハイブリッド離散アンカーにより Task B で `d=2: 0.72 / d=4: 0.82`（`text_cot` `0.70 / 0.60` を大幅突破）を達成したが、2つの課題が残った：
  1. `variance_reg_weight = 0.005` が弱すぎたため `avg_cosine_sim = 0.971`（`collapse_detected: true`）が発生し、連続空間を使う Task A も `0.00683/0.55` (`exp_008`) → `0.00835/0.62` へ悪化した。
  2. `anchor_max_hops = 4` のため未見 `d=8` が stride-2 となり `0.20` へ低下した。
- `exp_008`（Task A ベスト `0.00683 / 0.55`, `avg_cosine_sim = 0.241`）をベースに、以下 2 点を導入する：
  1. **崩壊完全防止＆空間幾何補助ロス強化 (`src/model.py`, `src/config.yaml`)**: `variance_reg_weight = 0.03`・サンプル間コサインしきい値 `0.40` により `avg_cosine_sim` を `0.20〜0.45` に安定制御し、`aux_graph_weight = 0.5`, `aux_spatial_mse_weight = 20.0`, `aux_spatial_col_weight = 80.0` で潜在空間の両タスク表現力を同時に引き上げる。
  2. **ハイブリッド離散アンカー `anchor_max_hops = 8` (`src/train.py`, `src/config.yaml`)**: `d=2, 4, 8` をすべて 1-hop 離散アンカー（最大 41 トークン < 64）、`d=16` を 2-hop 周期リセット（41 トークン）とし、`epochs: 3`, `lr: 6.0e-5` で 12 分上限内に完全収束（`SUCCESS`）させる。

## 変更ファイル
- `src/model.py`
- `src/train.py`
- `src/config.yaml`

## 期待される効果
- **`collapse_detected: false`**（`avg_cosine_sim ~ 0.20–0.45`）かつ高い `probe_acc_by_step`（`>= 0.25`）。
- **Task A**: MSE `<= 0.0070`（`text_cot`比 -38%以上）、衝突率 `<= 0.55`（`text_cot`比 -18%以上）で Phase 1 ゲートを大きく突破。
- **Task B**: `d=2 >= 0.72`, `d=4 >= 0.80`（`text_cot` `0.70 / 0.60` を大幅突破）、さらに未見 `d=8` も `>= 0.65` へ劇的回復し、Phase 1 ゲート条件を全面クリアする。

## 結果と考察（棄却・ロールバック）
- **崩壊解消・長距離グラフ**: `collapse_detected: false`（`avg_cosine_sim = 0.2802`）、`probe_acc[4] = 0.4000`（過去最高タイ）。さらに `anchor_max_hops = 8` により未見 `d=8` が `0.20 -> 0.60`（+40pt）、`d=16` が `0.64` へ大幅改善し、公式 `d=4` も `0.62`（`text_cot`超え）を達成。
- **短距離グラフ・空間の悪化**: 公式 `d=2` が `0.42` へ急落、Task A も `MSE 0.00856 / 衝突率 0.62`。未見診断で `N56->N56->...` の反復ループや存在しないノード `N92` の生成を確認。
- **原因特定**: `exp_005` と同じく、`lr > 5e-5`（`6e-5`）＋ `aux_graph_weight = 0.5` ＋ `variance_reg_weight = 0.03` の過剰な同時引き上げが LM デコーダの生成安定性を破壊した。
- **判定**: `d=2` 急落のため **棄却** し `src/` を `exp_008` へロールバック。次実験 `exp_011` で `lr = 5.0e-5`・`aux_graph_weight = 0.3` の安定設定に戻し、`variance_reg_weight = 0.015`（`cos_sim_margin = 0.50`）＋ `anchor_max_hops = 8` のスイートスポットを検証する。

