#!/usr/bin/env bash
# ==============================================================================
# Sortify-ML: High-Performance Multi-Model Training Suite (24GB VRAM)
# ==============================================================================
# Trains and evaluates diverse detection architectures on the Sortify dataset:
#   1. YOLO11m (Medium - Production Balanced)
#   2. YOLO11l (Large - Deep Feature Extraction)
#   3. YOLO11x (Extra Large - SOTA Single-Stage)
#   4. YOLO11x-highres (1024px High-Resolution - Fine-Grained Detection)
#   5. RT-DETR-l (Real-Time Detection Transformer Large)
#   6. RT-DETR-x (Real-Time Detection Transformer Extra-Large)
#   7. YOLOv10x (NMS-Free End-to-End)
#   8. YOLOv9e (PGI & GELAN Architecture)
#   9. Faster R-CNN (ResNet-50-FPN-v2 Two-Stage Baseline)
# ==============================================================================

set -e

# Default settings
DATASET_PATH="${DATASET_PATH:-Dataset/data.yaml}"
EPOCHS="${EPOCHS:-100}"
PROJECT="${PROJECT:-runs}"
DEVICE="${DEVICE:-0}"

# Help menu
usage() {
  echo "Usage: $0 [OPTIONS]"
  echo ""
  echo "Options:"
  echo "  --data PATH         Path to dataset data.yaml (default: Dataset/data.yaml)"
  echo "  --epochs N          Number of training epochs per model (default: 100)"
  echo "  --project DIR       Output runs directory (default: runs)"
  echo "  --device DEV        GPU device index or 'cpu' (default: 0)"
  echo "  --quick-benchmark   Run top 3 diverse architectures (YOLO11x, RT-DETR-l, YOLOv10x)"
  echo "  --full-benchmark    Run all 9 model architectures"
  echo "  --help              Show this help message"
  exit 0
}

MODE="quick"
while [[ $# -gt 0 ]]; do
  case $1 in
    --data) DATASET_PATH="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --quick-benchmark) MODE="quick"; shift ;;
    --full-benchmark) MODE="full"; shift ;;
    --help) usage ;;
    *) echo "Unknown option: $1"; usage ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

echo "================================================================================"
echo "SORTIFY-ML: STARTING MULTI-MODEL BENCHMARKING (24GB VRAM TARGET)"
echo "================================================================================"
echo "Dataset YAML:  $DATASET_PATH"
echo "Epochs:        $EPOCHS"
echo "Project Dir:   $PROJECT"
echo "Compute Device: $DEVICE"
echo "Execution Mode: $MODE"
echo "================================================================================"

# Verify Python environment
python3 -c "import torch, ultralytics; print(f'CUDA Available: {torch.cuda.is_available()}, Device Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

run_yolo() {
  local model_key="$1"
  local batch_size="$2"
  local img_size="${3:-640}"
  echo ""
  echo ">>> [Training] Model: $model_key | Batch: $batch_size | Resolution: ${img_size}px"
  python3 "$SCRIPT_DIR/train_models.py" \
    --model "$model_key" \
    --data "$DATASET_PATH" \
    --epochs "$EPOCHS" \
    --batch "$batch_size" \
    --imgsz "$img_size" \
    --device "$DEVICE" \
    --project "$PROJECT"
}

run_faster_rcnn() {
  local batch_size="${1:-8}"
  local dataset_folder="$(dirname "$DATASET_PATH")"
  echo ""
  echo ">>> [Training] Model: Faster R-CNN (ResNet-50-FPN-v2) | Batch: $batch_size"
  python3 "$SCRIPT_DIR/train_faster_rcnn.py" \
    --data "$dataset_folder" \
    --epochs 40 \
    --batch "$batch_size"
}

if [[ "$MODE" == "quick" ]]; then
  echo "Running Quick Benchmark (3 Key Representative SOTA Architectures)..."
  # 1. Flagship Single-stage (YOLO11x - 16 batch on 24GB)
  run_yolo "yolo11x" 16 640
  # 2. Vision Transformer Detector (RT-DETR-l - 16 batch on 24GB)
  run_yolo "rtdetr-l" 16 640
  # 3. NMS-free Dual-Assignment Detector (YOLOv10x - 16 batch on 24GB)
  run_yolo "yolov10x" 16 640
else
  echo "Running Full Benchmark Suite (9 Architectures)..."
  # YOLO11 Series
  run_yolo "yolo11m" 32 640
  run_yolo "yolo11l" 24 640
  run_yolo "yolo11x" 16 640
  run_yolo "yolo11x-highres" 8 1024

  # RT-DETR Vision Transformers
  run_yolo "rtdetr-l" 16 640
  run_yolo "rtdetr-x" 12 640

  # YOLOv10 NMS-Free
  run_yolo "yolov10x" 16 640

  # YOLOv9 PGI GELAN
  run_yolo "yolov9e" 16 640

  # Two-stage Anchor Baseline
  run_faster_rcnn 8
fi

echo ""
echo "================================================================================"
echo "GENERATING CONSOLIDATED BENCHMARK REPORT"
echo "================================================================================"
python3 "$SCRIPT_DIR/benchmark_comparator.py" \
  --runs-dirs "$PROJECT" "$ROOT_DIR/YOLOv11/runs" \
  --output-md "$ROOT_DIR/Summaries/benchmark_comparison.md" \
  --output-csv "$ROOT_DIR/Summaries/benchmark_comparison.csv"

echo "Benchmarking complete! Report saved to Summaries/benchmark_comparison.md"
