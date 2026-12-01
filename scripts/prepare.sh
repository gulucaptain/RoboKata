#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${PREP_GPU:?Set the allocated preparation GPU ID}"
PYTHON="${PYTHON:-python}"
: "${WORK:?Set WORK}" "${MODEL:?Set MODEL}" "${DINO:?Set DINO}"
if [[ ! -f "$WORK/plan.json" ]]; then
  echo 'Create plan.json with plan_manifest.py or prepare.py plan first.' >&2
  exit 1
fi
"$PYTHON" "$ROOT/roboicl/check_data.py" --work "$WORK" --workers 8 --output "$WORK/data-check.json"
"$PYTHON" "$ROOT/roboicl/prepare.py" stats --work "$WORK"
"$PYTHON" "$ROOT/roboicl/prepare.py" cache --work "$WORK" --model "$MODEL" --device cuda:0
"$PYTHON" "$ROOT/roboicl/prepare.py" verify --work "$WORK" --model "$MODEL"
"$PYTHON" "$ROOT/roboicl/demo_features.py" --work "$WORK" --encoder "$DINO" --output "$WORK/demo-dino.pt" --device cuda:0 --bf16
"$PYTHON" "$ROOT/roboicl/semantic_features.py" --work "$WORK" --encoder "$DINO" --output "$WORK/query-dino.pt" --device cuda:0 --bf16
"$PYTHON" "$ROOT/roboicl/semantic_features.py" --work "$WORK" --encoder "$DINO" --output "$WORK/query-dino.pt" --verify
