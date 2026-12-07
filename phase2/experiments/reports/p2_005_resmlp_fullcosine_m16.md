# p2_005_resmlp_fullcosine_m16

## 仮説
- `p2_003`（`mlp`, `bs=16`）は `irr_combined = 8.516` を達成したが、Epoch 13/20（`lr = 1.1e-4`）で 12 分上限に達し最終コサイン減衰が完了しなかった。また `p2_004` との比較で `LayerNorm` 付き MLP デコーダが `ConvTranspose1d` より圧倒的に高精度であることを確認した。
- `p2_003` をベースに、以下の 2 点を改善する：
  1. **残差 MLP デコーダ（`ResMLP`, `hidden_dim=768`）＋ローカル弦座標運動学ロス併用 (`src/decoder.py`, `src/train.py`)**: `LayerNorm -> Linear -> GELU` に残差ブロック 2 段を加えた高精度デコーダとし、グローバル座標ロスに加えて弦長不変なローカル座標 `(s, l)` での位置・速度・加速度ロス（重み `0.5`）を併用することで、短い軌道でもタイミング・横揺れの勾配が希釈されないようにする。
  2. **`epochs: 12` による完全コサイン減衰完走 (`src/config.yaml`)**: `bs=16` のまま 12 分上限内（約 10.5 分）で `lr` を最小値（`1.5e-5`）まで綺麗に減衰させ `SUCCESS` 完走する。

## 変更ファイル
- `src/decoder.py`
- `src/train.py`
- `src/config.yaml`

## 期待される効果
- 12 エポックが約 10〜11 分で `SUCCESS` 完走する。
- `collapse_detected: false`・`text_leakage_detected: false` を維持しつつ、`irr_combined` が **`>= 15.0`**（`combined_error <= 0.00035`）へさらに飛躍する。

## 結果と考察（棄却・ロールバック）
- **結果**: 12 エポック完走（`SUCCESS`, 11m29s）、`collapse_detected: false`、`text_leakage_detected: false` だったが、`irr_combined = 1.820`（`combined_error = 0.002845`）と `p2_003`（`8.516`）より大きく悪化。
- **原因**: `local_loss_weight = 0.5` の逆変換が弦長二乗 `1/len^2`（最大約 8 倍）で勾配を増幅し、さらに深い `ResMLPBlock` の初期分散が重なって Epoch 1 ロスが `0.0647`（`p2_003` は `0.0081`）へ悪化、12 エポック終了時も `loss = 0.00317`（`p2_003` は `0.00025`）で収束が阻害された。
- **判定**: **棄却** し `git checkout -- phase2/src/` で `p2_003` へロールバック。次実験 `p2_006` は `p2_003` から `epochs: 20 -> 12` の 1 変数のみを変更して完全コサイン減衰＋`SUCCESS` 完走の純粋効果を検証する。

