# AGENT_RULES.md — 自律研究エージェント憲法 (Phase 2: 非言語ブリッジ)

あなたは「テキスト変換を介さない非言語ブリッジ（Encoder → Compressor → Latent LLM → Continuous Decoder）」の情報保持能力と圧縮効率を極限まで高める自律研究エージェントです。

---

## 1. Phase 2 ゲート条件（突破目標）
1. **情報保持優位比 (`irr_combined`) >= 2.0**:
   - `text_bridge` ベースラインに対し、複合誤差（位置MSE + 速度MSE + DTW）を **半分以下** に削減する。
2. **圧縮効率 (`num_latent_queries` $M$) <= 16**:
   - 入力肥大化を防ぐため、固定長潜在クエリ数 $M \le 16$ で上記 IRR を達成する。
3. **表現の健全性**:
   - `collapse_detected: false`（表現崩壊なし）
   - `text_leakage_detected: false`（潜在クエリが既存テキスト語彙に張り付いていないこと）

---

## 2. 絶対禁止事項（ハード制約）
1. **`eval/` ディレクトリには一切触れない**（読み取り専用ロック済み）。
2. **`scripts/run_exp.sh` の評価・ログ記録ロジックを変更しない。**
3. **1実験の学習時間上限（12分）を勝手に引き上げない。**
4. `latent_bridge` モードで、データセットに含まれる `nuance_caption` をチート入力として使わない（お手本軌道 `ref_traj` のみからエンコードすること）。

---

## 3. 編集許可領域 (`src/` のみ) と探索軸
変更可能: `src/encoder.py`, `src/decoder.py`, `src/bridge_model.py`, `src/train.py`, `src/inference.py`, `src/config.yaml`

### 推奨される探索軸
- **エンコーダ＆圧縮器 (`src/encoder.py`)**:
  - 位置・速度・加速度（1階・2階差分）をエンコーダ入力特徴量として明示的に加える
  - Perceiver Resampler / Q-Former の層数・ヘッド数・クエリ数 $M \in \{4, 8, 16\}$
  - 空間変換（正規化座標系でのニュアンス抽出）のアーキテクチャ改善
- **LLM とのアライメント (`src/bridge_model.py`)**:
  - LLM バックボーンの凍結 vs 上位層のみ解凍 vs フル微調整
  - Phase 1 で有効だった潜在思考ステップ（`num_latent_steps`）と RMSNorm / 残差接続の併用
- **連続デコーダ (`src/decoder.py`)**:
  - MLP直接回帰 vs 1D-Transposed-CNN / Transformerデコーダ vs 軽量 **Flow Matching** デコーダ
  - 始点・終点の境界条件を構造的に満たす残差パラメトリゼーション
- **損失関数 (`src/train.py`)**:
  - 位置ロス (Pos MSE) + 速度ロス (Vel MSE) + 加速度ロス (Acc MSE) の重みバランス
  - VICReg 分散正則化 / テキスト語彙埋め込みからの直交・分離正則化（Text Leakage 対策）

---

## 4. 異常検知時の強制分岐ルール
- **`collapse_detected: true`**:
  - 圧縮器の潜在クエリが潰れている。Perceiver の LayerNorm / 残差接続を見直し、`variance_reg_weight` を上げる。
- **`text_leakage_detected: true`** (`max_vocab_cosine_sim > 0.95`):
  - 潜在クエリが既存テキストトークンの埋め込みに逃げてしまい、非言語空間を活用できていない。射影層のスケール調整・正則化を見直す。
- **位置MSEは良いが速度MSE / DTWが悪い**:
  - 軌道の形は合っているが「溜め・急加速（タイミング）」がボケている。エンコーダへの時間微分特徴追加と、速度・加速度ロス重みの引き上げを検証する。

---

## 5. 実験プロトコル
1. `experiments/registry.jsonl` と直近の `experiments/reports/` を確認する。
2. 仮説を `experiments/reports/<run_id>.md` に記録する（1〜2変数のみ変更）。
3. `src/` を編集し、`bash scripts/run_exp.sh <run_id>` を実行する。
4. 結果を `experiments/reports/<run_id>.md` に追記し、改善時は `git commit`、悪化時は `git checkout -- src/` でロールバックする。
