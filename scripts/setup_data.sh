#!/usr/bin/env bash
set -euo pipefail

echo "[setup_data] Generating Phase 1 synthetic datasets..."

python3 data/gen_spatial.py --num_samples 2000 --seed 42 --out data/train_spatial.jsonl
python3 data/gen_graph.py --samples_per_depth 500 --depths 2 4 8 16 --seed 42 --out data/train_graph.jsonl

chmod -R u+w eval/ 2>/dev/null || true
python3 data/gen_spatial.py --num_samples 200 --seed 9999 --out eval/test_sets/test_spatial.jsonl
python3 data/gen_graph.py --samples_per_depth 50 --depths 2 4 8 16 --seed 9999 --out eval/test_sets/test_graph.jsonl

chmod -R a-w eval/
echo "[setup_data] Done! eval/ is now locked as read-only."
