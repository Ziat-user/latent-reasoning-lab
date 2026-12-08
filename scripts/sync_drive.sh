#!/usr/bin/env bash
# 大容量ファイル（データ・テストセット・チェックポイント）を Google Drive と同期する。
# Usage: bash scripts/sync_drive.sh <phaseN> [push|pull]
#   Drive 側の配置: gdrive:latent-reasoning-lab/<phaseN>/{data,test_sets,checkpoints}/
set -euo pipefail

cd "$(dirname "$0")/.."

PHASE="${1:-}"
ACTION="${2:-push}"
if [ -z "${PHASE}" ] || [ ! -d "${PHASE}" ]; then
  echo "Usage: bash scripts/sync_drive.sh <phaseN> [push|pull]"
  echo "Available phases: $(ls -d phase*/ 2>/dev/null | tr -d '/' | tr '\n' ' ')"
  exit 1
fi

REMOTE_BASE="gdrive:latent-reasoning-lab/${PHASE}"

if [ "${ACTION}" = "push" ]; then
  echo "[sync_drive] Pushing ${PHASE}/ data, test_sets, checkpoints to ${REMOTE_BASE}..."
  rclone copy "${PHASE}/data/" "${REMOTE_BASE}/data/" --include "*.jsonl" --progress
  rclone copy "${PHASE}/eval/test_sets/" "${REMOTE_BASE}/test_sets/" --include "*.jsonl" --progress
  rclone copy "${PHASE}/checkpoints/" "${REMOTE_BASE}/checkpoints/" --progress
elif [ "${ACTION}" = "pull" ]; then
  echo "[sync_drive] Pulling ${PHASE}/ data, checkpoints from ${REMOTE_BASE}..."
  rclone copy "${REMOTE_BASE}/data/" "${PHASE}/data/" --progress
  rclone copy "${REMOTE_BASE}/checkpoints/" "${PHASE}/checkpoints/" --progress
else
  echo "Usage: bash scripts/sync_drive.sh <phaseN> [push|pull]"
  exit 1
fi
