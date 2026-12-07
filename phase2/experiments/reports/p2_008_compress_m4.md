# p2_008_compress_m4

## 仮説
- `p2_006`（`M=16`: `IRR=10.482`）および `p2_007`（`M=8`: `IRR=9.132`）により、非常に緩やかな圧縮劣化曲線が確認された。
- さらに極限圧縮 **`num_latent_queries: 8 -> 4`**（32フレーム=64自由度の連続軌道をわずか 4 個の非言語潜在トークンへ圧縮）を検証し、パレートフロンティア $M \in \{16, 8, 4\}$ を完結させる。

## 変更ファイル
- `src/config.yaml`

## 期待される効果
- `M = 4` でも `collapse_detected: false`・`text_leakage_detected: false` を維持し、Phase 2 ゲート（`irr_combined >= 2.0`）を大きく上回る `irr_combined >= 6.0` を達成する。

## 結果と考察（極限圧縮パレート点記録・ゲート大幅突破）
- **完走**: 12 エポック `SUCCESS`（11分9秒）。
- **精度 (`M = 4`)**: `pos_mse = 6.9e-5`（30.2x）、`vel_mse = 1.0e-5`（12.6x）、`dtw_distance = 0.00393`（4.7x）、`combined_error = 0.000565`。
- **IRR・ゲート判定**: **`irr_combined = 9.165`**（`gate_passed: true`、ゲート 2.0 の **4.58倍**）。`M = 8`（`9.132`）すら僅かに上回り、32フレームの連続ニュアンス軌道をわずか 4 個の非言語トークンへ無損失に近い精度で圧縮できることを実証。
- **健全性**: `collapse_detected: false`（`avg_cosine_sim = 0.0256`, `mean_dim_variance = 0.0257`）、`text_leakage_detected: false`（`max_vocab_cosine_sim = 0.1147`）。
- **最終構成**: `src/config.yaml` は最高 IRR を記録した `p2_006`（`M = 16`, `IRR = 10.482`）に揃えつつ、$M \in \{16, 8, 4\}$ の全パレート検証結果を `experiments/` に記録して Phase 2 完了（タグ `p2-candidate-v1`）とする。

