#!/usr/bin/env bash
set -euo pipefail

REMOTE_BASE="gdrive:latent-reasoning-lab"
ACTION="${1:-push}"

if [ "${ACTION}" = "push" ]; then
  echo "[sync_drive] Pushing data/ and checkpoints/ to ${REMOTE_BASE}..."
  rclone copy data/ "${REMOTE_BASE}/data/" --include "*.jsonl" --progress
  rclone copy eval/test_sets/ "${REMOTE_BASE}/test_sets/" --include "*.jsonl" --progress
  rclone copy checkpoints/ "${REMOTE_BASE}/checkpoints/" --progress
elif [ "${ACTION}" = "pull" ]; then
  echo "[sync_drive] Pulling data/ and checkpoints/ from ${REMOTE_BASE}..."
  rclone copy "${REMOTE_BASE}/data/" data/ --progress
  rclone copy "${REMOTE_BASE}/checkpoints/" checkpoints/ --progress
else
  echo "Usage: bash scripts/sync_drive.sh [push|pull]"
  exit 1
fi
