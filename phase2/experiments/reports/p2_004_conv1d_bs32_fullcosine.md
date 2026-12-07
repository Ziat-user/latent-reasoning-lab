# p2_004_conv1d_bs32_fullcosine

## 仮説
- `p2_003` は `irr_combined = 8.516` で Phase 2 ゲートを大きく突破したが、12 分上限で Epoch 13/20（`lr = 1.1e-4`）打ち切りとなりコサイン LR 最終減衰が完了しておらず、また MLP デコーダは各フレームを独立に予測しているため時間方向の局所平滑性・振動波形の再現に伸びしろがある。
- `p2_003` をベースに、以下の 2 変数のみを変更する：
  1. **`decoder_type: "mlp" -> "conv1d"` (`src/config.yaml`)**: 1D-Transposed-CNN デコーダにより時間連続性・微振動波形の帰納バイアスを導入し、`vel_mse` と `dtw_distance` をさらに削減する。
  2. **`batch_size: 16 -> 32` (`src/config.yaml`, `lr: 4.0e-4`, `backbone_lr: 6.0e-5`)**: VRAM 余裕（3.5GB / 16GB）を活用してエポック速度を約 1.8 倍に高め、20 エポック全行程を 12 分上限内で `SUCCESS` 完走・完全コサイン減衰させる。

## 変更ファイル
- `src/config.yaml`

## 期待される効果
- 20 エポックが約 7〜8 分で `SUCCESS` 完走する。
- `collapse_detected: false`・`text_leakage_detected: false` を維持しつつ、`irr_combined` が `8.516` をさらに大きく上回る（`>= 12.0` 目標）。

## 結果と考察（棄却・ロールバック）
- **結果**: 20 エポック完走（`SUCCESS`, 10m36s）、`gate_passed: true`、`collapse_detected: false`、`text_leakage_detected: false` だったが、`irr_combined = 3.037`（`pos_mse=3.61e-4, vel_mse=5e-5, dtw=0.0084`）と `p2_003`（`8.516`）から大幅後退。
- **原因**: `conv1d` 経路には入力 `LayerNorm` が無く、`ConvTranspose1d` が速度誤差（`vel_mse` 5倍悪化）を増幅したこと、および `batch_size=32` で総更新回数が減少したため。
- **判定**: `p2_003`（`8.516`）より悪化のため **棄却** し `git checkout -- phase2/src/` でロールバック。次実験 `p2_005` で `mlp` 経路を強化（残差 MLP + ローカル運動学ロス併用 + `epochs: 12` 完走）する。

