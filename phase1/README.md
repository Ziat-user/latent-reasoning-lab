# Latent Reasoning Lab — Phase 1 (Latent CoT Drift)

LLMの推論を自然言語から分離し、潜在空間内での推論（Coconut型）の優位性とドリフト限界（Representation Drift）を自律エージェントで検証するフェーズです。

**状態: 完了** — `exp_015_depth_indexed_anchors`（MSE 0.00735 / -35.5%, col 0.57 / -14.9%, d2 0.70, d4 0.78, unseen d8 0.56 / d16 0.56, collapse=false）。タグ `p1-candidate-v1`。
詳細は `experiments/registry.jsonl` と `experiments/reports/` を参照してください。

## 想定環境
- **ローカル（自律実験の主戦場）**: WSL2 / Ubuntu + RTX 5080 (VRAM 16GB, Blackwell / CUDA 12.8)
- **リモート（スケール検証）**: Google Colab Pro (A100 / L4 等) + Google Drive
- **管理**: Git (コード・設定・ログ) + `rclone` (大容量データ・チェックポイント, 直下の `scripts/sync_drive.sh phase1`)

---

## 立ち上げ手順 (WSL2)

### 1. 環境
リポジトリ直下の共有 `.venv` を使います（構築手順は直下の `README.md` を参照）。
```bash
cd phase1                       # 以下のパスはすべて phase1/ 基準
source ../.venv/bin/activate
```

### 2. データ生成と評価ハーネスのロック
```bash
bash scripts/setup_data.sh
```
これにより `data/` 配下に学習用データ、`eval/test_sets/` に固定テストセットが生成され、`eval/` ディレクトリが読み取り専用（`chmod -R a-w eval/`）にロックされます。

### 3. ベースライン計測 (Run 0)
最初に「テキストCoT」と「素のCoconut（ドリフト対策なし）」の2つを計測し、`experiments/registry.jsonl` に基準スコアを刻みます。
```bash
# Run 0a: テキストCoTベースライン
bash scripts/run_exp.sh exp_000_text_cot --mode text_cot

# Run 0b: 素のCoconutベースライン
bash scripts/run_exp.sh exp_001_coconut_vanilla --mode coconut
```

### 4. エージェント起動
`phase1/` をカレントにしてコーディングエージェント（Claude Code / Codex / Cursor 等）を起動し、`AGENT_RULES.md` を読み込ませて自律ループを開始します。

```text
AGENT_RULES.md を熟読し、experiments/registry.jsonl のベースラインを超えるまで
src/ の改変と `bash scripts/run_exp.sh <run_id>` の実行を繰り返してください。
```

---

## Colab への昇格テスト
Phase 1 ゲート条件を超えたコミットにタグを打ち（例: `git tag p1-candidate-v1 && git push --tags`）、`colab/scaleup_runner.ipynb` を Google Colab 上で開いて該当タグを指定し、3B/7B モデルでの再現検証を行います。
