# Latent Reasoning Lab — Phase 2 (Non-Verbal Bridge)

テキスト変換（言語ボトルネック）を挟まず、**エンコーダ → 固定長潜在クエリ圧縮 → 潜在推論器 (Qwen2.5-0.5B) → 連続デコーダ** を直結することで、言葉にできない「絶妙な間・緩急・ニュアンス」を欠落なく転写できるかを検証する自律研究リポジトリです。

## ベンチマークタスク：モーション・ニュアンス転写
- **入力**:
  1. お手本モーション軌道（32フレーム×2D座標）。裏では「溜め（イーズイン）」「急加速」「オーバーシュート」「微振動（リズム）」の連続パラメータで生成。
  2. 新しい始点・終点・回転角・スケール条件。
- **出力**: お手本の「間・リズム・跳ね方」だけを正確に抽出し、新しい幾何条件へ転写した32フレーム軌道。
- **対照比較**:
  - `text_bridge`（ベースライン）: お手本モーションをテキスト記述（言語キャプション）に変換してから LLM へ渡す。
  - `latent_bridge`（提案方式）: テキスト変換を行わず、Motion Encoder + Perceiver Resampler で固定長 $M$ 個の潜在ベクトルに圧縮し、LLM の入力埋め込みへ直接注入する。

---

## WSL2 (RTX 5080) 立ち上げ手順

```bash
# 0. 作業ディレクトリは常に phase2/（以下のパスはすべて phase2/ 基準）
cd phase2

# 1. 仮想環境: リポジトリ直下の .venv を共有（依存は Phase 1 の部分集合なので追加インストール不要）
source ../.venv/bin/activate
# ※ `uv pip install -e .` は不要。両フェーズとも top-level パッケージ名が `src` のため、
#    `python3 -m src.train` はカレントディレクトリの src/ が優先される。

# 2. データ生成 & eval/ の読み取り専用ロック
bash scripts/setup_data.sh

# 3. ベースライン計測 (Run 0)
# Run 0a: テキスト経由ベースライン（必ず最初に実行して IRR の基準を刻む）
bash scripts/run_exp.sh p2_000_text_bridge --mode text_bridge

# Run 0b: 素の非言語ブリッジ（M=16, 線形/MLPデコーダ）
bash scripts/run_exp.sh p2_001_latent_vanilla --mode latent_bridge
```

Run 0 が完了したら、コーディングエージェントに `AGENT_RULES.md` を渡して自律ループを開始してください。
