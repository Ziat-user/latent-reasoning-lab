#!/usr/bin/env bash
set -euo pipefail

echo "[setup_data] Generating Phase 2 motion nuance transfer datasets..."
python3 data/gen_motion.py --num_samples 3000 --seed 42 --out data/train_motion.jsonl

chmod -R u+w eval/ 2>/dev/null || true
python3 data/gen_motion.py --num_samples 250 --seed 9999 --out eval/test_sets/test_motion.jsonl

chmod -R a-w eval/
echo "[setup_data] Done! eval/ is now locked as read-only."
