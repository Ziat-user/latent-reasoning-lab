# p2_003_kvcache_scale_multireadout

## 仮説
- `p2_002` で `irr_combined` は `0.555 -> 1.493` へ大幅改善したが、以下の 2 つの構造的ボトルネックが残っている：
  1. **バックボーン計算効率とスケール不整合・単一トークン読み出し (`src/bridge_model.py`)**:
     - `self.backbone(..., use_cache=False)` が毎潜在ステップで全系列と 15 万語彙 `lm_head` を再計算しており、8 エポックで 9.7 分かかっている。`self.backbone.model(..., use_cache=True)` へ置換すれば約 4 倍高速化できる。
     - `bridge_latents`（`mean_dim_variance = 2.12`）および `next_e = step_norm(h_last)`（RMS `1.0`）が Qwen2.5 入力埋め込み（RMS `0.0156`）と大きく乖離している。RMSNorm + 学習可能スケール（`bridge_scale` 初期値 `0.15`、`latent_scale` 初期値 `embed_rms`）＋残差減衰（`alpha = 0.7`）で整合させる。
     - 最終1トークン `h_last` だけでなく、LLM 通過後のブリッジ領域平均・潜在思考ステップ平均・最終トークンの3表現を融合してデコーダへ渡すことで情報ボトルネックを解消する。
  2. **学習スケジュールと崩壊正則化の適正化 (`src/train.py`, `src/config.yaml`)**:
     - `var_loss` の `relu(0.5 - std)` が軌道ロスを圧倒していたため、スケール不変なサンプル間コサイン類似度ペナルティ（`margin=0.45`）＋穏健な分散下限（`std >= 0.1`）＋小さな重み（`0.005`）へ変更する。
     - 高速化により 12 分上限内で **20 エポック**＋Cosine LR スケジュール（5% warmup）を完全収束させる。

## 変更ファイル
- `src/bridge_model.py`
- `src/train.py`
- `src/config.yaml`

## 期待される効果
- 20 エポックが約 6〜7 分で `SUCCESS` 完走する。
- `collapse_detected: false`・`text_leakage_detected: false` を維持したまま、`irr_combined` が **`>= 3.0`**（Phase 2 ゲート `>= 2.0` を大きく突破）へ飛躍する。

## 結果と考察（採択・Phase 2 ゲート初突破！）
- **圧倒的精度向上**:
  - `pos_mse`: `0.002084` (`text_bridge`) → **`0.000083`**（**25.1x 改善**）
  - `vel_mse`: `0.000126` → **`0.000010`**（**12.6x 改善**）
  - `dtw_distance`: `0.01830` → **`0.00422`**（**4.3x 改善**）
  - `combined_error`: `0.005178` → **`0.000608`**
- **IRR・ゲート判定**: **`irr_combined = 8.516`**、**`gate_passed: true`**（ゲート目標 `>= 2.0` を 4.2 倍以上突破）。
- **健全性**: `collapse_detected: false`（`avg_cosine_sim = 0.0229`, `mean_dim_variance = 0.0282`）、`text_leakage_detected: false`（`max_vocab_cosine_sim = 0.1153`）、`M = 16`。
- **さらなる改善余地**: Epoch 13/20（`lr = 1.1e-4`）で 12 分上限（`TIMEOUT_SAVED`）到達のためコサイン LR 減衰が未完了。`batch_size=32` での `SUCCESS` 完走と `conv1d` デコーダ、さらに圧縮率探索（`M=8, 4`）を検証する。
- **判定**: **採択（Phase 2 ゲート突破）**。

