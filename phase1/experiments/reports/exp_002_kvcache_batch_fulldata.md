# exp_002_kvcache_batch_fulldata

## 仮説
- `exp_001_coconut_vanilla` は潜在ステップごとに `use_cache=False` でフル forward（不要な `lm_head` 射影含む）を行い、かつ `src/train.py` が実質 `batch_size=1` でループしていたため 12 分上限で `TIMEOUT_SAVED`（624 step・Epoch 2 の約25%）となり、さらに `max_train_samples_per_task=1000` のせいで `train_graph.jsonl` の `d=8, 16` が一切学習されていなかった。
- ドリフト抑制モジュール自体はまだ素のまま（`norm_type: none`, `residual_alpha: 1.0`, `use_thought_mlp: false`）に固定し、まず以下のみを改善する：
  1. `src/model.py`: `backbone.model` + KVキャッシュ（`use_cache=True`）による高速な潜在ステップ学習・推論。
  2. `src/train.py` & `src/config.yaml`: 左パディング prompt＋右パディング target による真のミニバッチ学習（`batch_size=8`, `grad_accum_steps=2` で実効バッチサイズ 16 維持）、Cosine LR スケジュール、`max_train_samples_per_task=2000`（全4,000件・全深度）、`epochs=3`（`curriculum_stages=2` で Epoch 2〜3 を完全潜在モードで学習）。

## 変更ファイル
- `src/model.py`
- `src/train.py`
- `src/config.yaml`

## 期待される効果
- 学習スループットが数倍向上し、12分以内に 3 エポック完走（`SUCCESS`）する。
- 全データ・完全カリキュラム学習により、Task A（MSE・衝突率）および Task B（正答率）ともに `exp_001_coconut_vanilla` から明確に改善する。

## 結果と考察（採択）
- **Task A (Spatial)**: MSE `0.00736`（`text_cot` `0.01140` 比 **-35.4%改善**）、衝突率 `0.55`（`text_cot` `0.67` 比 **-17.9%改善**）。Phase 1 Task A ゲート条件（+10%以上改善）を初手で突破。
- **Task B (Graph)**: `d=2: 0.62`（`exp_001` `0.52` → `+10pt`）、`d=4: 0.52`（`exp_001` `0.48` → `+4pt`）。ただし `text_cot`（`0.70 / 0.60`）比で `-8pt` であり、Phase 1 目標（-5%以内＋`d_cross`最大化）には未達。
- **ドリフト・崩壊診断**: `collapse_detected: false` だが `avg_cosine_sim = 0.9309` と極めて高く、`probe_acc_by_step` も `0.00〜0.033` に低迷。生の隠れ状態（RMS ~10.1）をそのまま入力埋め込み（RMS ~0.0156）へ注入する約650倍のスケール不整合と、中間状態への監督欠如が主因と考えられる。
- **判定**: **採択**（全指標が `exp_001` から大幅改善）。次実験 `exp_003` でスケール整合＋正規化＋残差減衰によるドリフト抑制モジュールを検証する。

