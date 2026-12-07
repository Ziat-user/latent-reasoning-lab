# Latent Reasoning Lab

## フェーズ構成
| Phase | 場所 | 状態 |
|---|---|---|
| Phase 1: 潜在推論のドリフト検証 | リポジトリ直下 (`src/`, `eval/`, `experiments/` …) | **完了** — `exp_015_depth_indexed_anchors` (commit `4020178`)。詳細は `experiments/registry.jsonl` / `experiments/reports/` |
| Phase 2: 非言語ブリッジ | [`phase2/`](phase2/README.md) | 着手前（データ生成・Run 0 未実施） |

- Phase 2 の作業は **必ず `cd phase2` してから** 行う（スクリプト・評価・`git checkout -- src/` はすべて `phase2/` 基準の相対パス）。
- 仮想環境は直下の `.venv` を共有する。Phase 2 の依存は Phase 1 の部分集合なので追加インストール不要。
- エージェントも `phase2/` をカレントにして起動する（`phase2/AGENT_RULES.md` / `phase2/.gemini/settings.json` が読まれる）。

---

# Phase 1 (Starter)

LLMの推論を自然言語から分離し、潜在空間内での推論（Coconut型）の優位性とドリフト限界（Representation Drift）を自律エージェントで検証するための実験リポジトリです。

## 想定環境
- **ローカル（自律実験の主戦場）**: WSL2 / Ubuntu + RTX 5080 (VRAM 16GB, Blackwell / CUDA 12.8)
- **リモート（スケール検証）**: Google Colab Pro (A100 / L4 等) + Google Drive
- **管理**: Git (コード・設定・ログ) + `rclone` (大容量データ・チェックポイント)

---

## 立ち上げ 4 ステップ (WSL2)

### 1. 環境構築 (`uv` 推奨)
```bash
# uv 未導入の場合
curl -LsSf https://astral.sh/uv/install.sh | sh

# 仮想環境作成 & 依存関係インストール
uv venv --python 3.11
source .venv/bin/activate

# RTX 5080 (Blackwell) 向けに PyTorch (CUDA 12.8) を導入
uv pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
uv pip install -e .
```
*(※PyTorch 2.7+ 安定版が CUDA 12.8 をサポートしている場合は `--pre` なしでインストールしてください)*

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
コーディングエージェント（Claude Code / Codex / Cursor 等）に `AGENT_RULES.md` を読み込ませ、自律ループを開始します。

```text
AGENT_RULES.md を熟読し、experiments/registry.jsonl のベースラインを超えるまで
src/ の改変と `bash scripts/run_exp.sh <run_id>` の実行を繰り返してください。
```

---

## Colab への昇格テスト
Phase 1 ゲート条件を超えたコミットにタグを打ち（例: `git tag p1-candidate-v1 && git push --tags`）、`colab/scaleup_runner.ipynb` を Google Colab 上で開いて該当タグを指定し、3B/7B モデルでの再現検証を行います。
