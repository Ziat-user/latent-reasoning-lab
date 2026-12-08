#!/usr/bin/env bash
# Phase 3 データ生成 & eval/ の読み取り専用ロック
#   data/train.jsonl          : 学習用（学習用の言い回し・組み合わせのみ）
#   eval/val_sets/{iid,para,comp}.jsonl : 検証用（エージェントの実験ループで使う）
#   eval/heldout/{iid,para,comp}.jsonl  : 本番テスト（フェーズ終了時に人間が 1 回だけ使う）
set -euo pipefail
cd "$(dirname "$0")/.."

GEN="python3 data/gen_instructed_motion.py"
echo "[setup_data] Generating Phase 3 instructed motion transfer datasets..."
$GEN --split train --num_samples 4000 --seed 42 --out data/train.jsonl

chmod -R u+w eval/ 2>/dev/null || true
$GEN --split iid  --num_samples 200 --seed 1001 --out eval/val_sets/iid.jsonl
$GEN --split para --phrase_set val --num_samples 200 --seed 1002 --out eval/val_sets/para.jsonl
$GEN --split comp --phrase_set val --num_samples 200 --seed 1003 --out eval/val_sets/comp.jsonl
$GEN --split iid  --num_samples 200 --seed 2001 --out eval/heldout/iid.jsonl
$GEN --split para --phrase_set heldout --num_samples 200 --seed 2002 --out eval/heldout/para.jsonl
$GEN --split comp --phrase_set heldout --num_samples 200 --seed 2003 --out eval/heldout/comp.jsonl

chmod -R a-w eval/
echo "[setup_data] Done! eval/ is now locked as read-only."
