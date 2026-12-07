# p2_007_compress_m8

## 仮説
- `p2_006`（`M = 16`）は `irr_combined = 10.482`（`SUCCESS`, 非崩壊・非リーク）を達成した。
- 本タスクの背後にある連続ニュアンス自由度は 7 パラメータ（`ease_in`, `accel_shift`, `overshoot`, `wobble_amp`, `wobble_freq`, `wobble_phase`, `arc_bend`）であり、Perceiver Resampler の潜在クエリ数を **`M = 16 -> 8`** へ半減させても情報をほぼ欠落させず、むしろ各クエリへの勾配集中と系列短縮によって同等以上の IRR を達成できる可能性がある。
- `p2_006` から **`num_latent_queries: 16 -> 8`** の **1 変数のみ** を変更して検証する。

## 変更ファイル
- `src/config.yaml`

## 期待される効果
- `M = 8`（2 倍高圧縮）で `collapse_detected: false`・`text_leakage_detected: false` を維持しつつ、`irr_combined >= 8.0`（`p2_006` 並み、または上回り）を `SUCCESS` 完走で達成する。

## 結果と考察（パレート点記録・ゲート大幅突破）
- **完走**: 12 エポック `SUCCESS`（10分58秒）。
- **精度 (`M = 8`)**: `pos_mse = 7.5e-5`（27.8x）、`vel_mse = 1.0e-5`（12.6x）、`dtw_distance = 0.00390`（4.7x）、`combined_error = 0.000567`。
- **IRR・ゲート判定**: **`irr_combined = 9.132`**（`gate_passed: true`）。クエリ数を `16 -> 8` へ半減しても IRR 低下はわずか `-12.9%`（`10.482 -> 9.132`）に留まり、極めて高い圧縮効率を実証。
- **健全性**: `collapse_detected: false`（`avg_cosine_sim = 0.0301`）、`text_leakage_detected: false`（`max_vocab_cosine_sim = 0.1139`）。
- **次ステップ**: `p2_008_compress_m4`（`M = 4`）でさらなる極限圧縮の境界を計測する。

