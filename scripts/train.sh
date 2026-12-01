#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON:-python}" "$ROOT/roboicl/launch.py" \
  --gpu-ids "${TRAIN_GPUS:?Set the allocated training GPU IDs}" \
  --work "${WORK:?Set WORK}" --model "${MODEL:?Set MODEL}" \
  --empty-text "${EMPTY_TEXT:?Set EMPTY_TEXT}" --run-dir "${RUN:?Set RUN}" "$@"
