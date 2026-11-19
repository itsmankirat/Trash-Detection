#!/usr/bin/env bash
# ==============================================================================
# Sortify-ML: Single-Model Training Launcher (24GB VRAM)
# ==============================================================================
# Quick one-liner runner for any single architecture:
#   ./run_single_model.sh yolo11x
#   ./run_single_model.sh rtdetr-l 16 640
#   ./run_single_model.sh yolo11x-highres 8 1024
# ==============================================================================

set -e

MODEL="${1:-yolo11m}"
BATCH="${2:-16}"
IMGSZ="${3:-640}"
EPOCHS="${4:-100}"
DATA="${5:-Dataset/data.yaml}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Launching training for: $MODEL (batch=$BATCH, imgsz=$IMGSZ, epochs=$EPOCHS)"

python3 "$SCRIPT_DIR/train_models.py" \
  --model "$MODEL" \
  --batch "$BATCH" \
  --imgsz "$IMGSZ" \
  --epochs "$EPOCHS" \
  --data "$DATA"
