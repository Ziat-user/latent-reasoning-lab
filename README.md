# Latent Reasoning Lab

LLM の推論・情報伝達を自然言語から切り離し、潜在空間で行うことの優位性と限界を、フェーズごとに自律研究エージェントで検証するリポジトリです。

## フェーズ一覧
| Phase | ディレクトリ | テーマ | 状態 |
|---|---|---|---|
| 1 | [`phase1/`](phase1/README.md) | 潜在推論（Coconut 型）のドリフト検証 | **完了** — `exp_015_depth_indexed_anchors`（タグ `p1-candidate-v1`） |
| 2 | [`phase2/`](phase2/README.md) | 非言語ブリッジ（モーション・ニュアンス転写） | **完了** — `p2_006_p2003_fullcosine_12ep`（IRR 10.482, M=16, タグ `p2-candidate-v1`） |
| 3 | [`phase3/`](phase3/README.md) | 言語指示つきニュアンス転写（潜在ブリッジは LLM なし対照より汎化するか） | **Run 0 完了・自律ループ前** |

各フェーズの実験記録は `phaseN/experiments/registry.jsonl` と `phaseN/experiments/reports/` にあります。

**完了後の再検証（2026-12-07）**
- Phase 1: 公式評価は d=2/4 しか測っていなかった。全深度で測り直すと、Task B（二択、チャンス 0.5）の latent 系は深度を問わずほぼチャンスレベルだった。最終モデル exp_015 は、公式の生成上限 48 トークンで d=16 が 0.00 になる。Task A の改善は頑健。→ [`phase1/experiments/reports/reeval_full_depth.md`](phase1/experiments/reports/reeval_full_depth.md)
- Phase 2: キャプション版を現行コードで再計測すると、latent との差は 10.48 倍から 5.72 倍に縮む。LLM を使わない MLP の方が latent より 4〜29 倍正確だった。→ [`phase2/experiments/reports/p2_009-012_baselines_numeric_mlp.md`](phase2/experiments/reports/p2_009-012_baselines_numeric_mlp.md)

## ディレクトリ構成
```
latent-reasoning-lab/
├── README.md            ← このファイル（フェーズ一覧・共通ルール）
├── pyproject.toml       ← 全フェーズ共通の依存定義
├── .venv/               ← 全フェーズ共通の仮想環境（git 管理外）
├── scripts/
│   ├── new_phase.sh     ← 新フェーズの雛形を作る
│   └── sync_drive.sh    ← データ・チェックポイントを Google Drive と同期
├── phase1/              ← 各フェーズは自己完結
│   ├── README.md / AGENT_RULES.md / CLAUDE.md / .claude/ / .gemini/
│   ├── src/  eval/  data/  scripts/  experiments/
│   └── checkpoints/     （git 管理外）
├── phase2/
└── phaseN/ ...
```

## 共通ルール
- **作業は必ず `cd phaseN` してから行う。** スクリプト・評価・`git checkout -- src/` はすべてフェーズのディレクトリ基準の相対パスです。
- **エージェントもフェーズのディレクトリをカレントにして起動する。** そのフェーズの `AGENT_RULES.md` と、エージェントごとの設定が読まれます。
  - Claude Code: `CLAUDE.md`（`@AGENT_RULES.md` を取り込む）と `.claude/settings.json`。許可するコマンドは Gemini の設定と同じです。加えて `eval/`・`scripts/`・registry の編集、テストセットの読み取り、`chmod`、`git push`、`git reset` を禁止し、Bash のタイムアウトを 30 分に延ばしています。
  - Gemini CLI: `.gemini/settings.json`（git 管理外）
- **他フェーズのディレクトリは変更しない。** 完了したフェーズは凍結し、前フェーズの成果を使うときはコピーして持ってきます。
- **run_id はフェーズ接頭辞を付ける**（`p2_003_...`, `p3_000_...`。Phase 1 は歴史的経緯で `exp_NNN_...`）。
- **ゲートを通過したコミットにはタグを付ける**（`pN-candidate-vK`）。
- コミットメッセージにはフェーズを入れる（例: `exp(p3): p3_004_... - rejected (...)`）。
- 各フェーズの `src/` はいずれもパッケージ名 `src` なので、`pip install -e` でパッケージとしては入れません。`python3 -m src.train` を実行すると、カレントディレクトリの `src/` が使われます。

## 環境構築（初回のみ・WSL2 / RTX 5080）
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv 未導入の場合
uv venv --python 3.11
source .venv/bin/activate
uv pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
uv pip install -e .        # 共通依存のみが入る（パッケージは入らない）
```
*(※PyTorch 2.7+ 安定版が CUDA 12.8 をサポートしている場合は `--pre` なしでインストールしてください)*

新しいフェーズで依存が増えたら、直下の `pyproject.toml` に追記して `uv pip install -e .` を再実行します。

## 新しいフェーズの始め方
```bash
bash scripts/new_phase.sh 3 "フェーズ名"
```
1. `phase3/README.md`（目的・タスク・手順）と `phase3/AGENT_RULES.md`（禁止事項・ゲート条件・ループ手順）を書きます。
2. `src/` `eval/` `data/` `scripts/`（`setup_data.sh`, `run_exp.sh`）を実装します。前フェーズのものを流用する場合はコピーしてください。
3. 上のフェーズ一覧に 1 行追加します。
4. `cd phase3` → `setup_data.sh` → Run 0（ベースライン）→ エージェント起動、の順に進めます。

## 大容量ファイルの同期（Google Drive / rclone）
```bash
bash scripts/sync_drive.sh phase2 push    # phase2/ の data, test_sets, checkpoints を送る
bash scripts/sync_drive.sh phase2 pull
```
Drive 側は `gdrive:latent-reasoning-lab/<phaseN>/` 以下にフェーズ別に置かれます。
