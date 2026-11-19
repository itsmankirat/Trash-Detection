# Sortify-ML: Multi-Model Benchmarking & Training Suite (24GB VRAM)

This directory contains production scripts to train, evaluate, and benchmark diverse computer vision architectures on the Sortify dataset, tuned specifically for **24GB VRAM GPUs** (e.g., NVIDIA RTX 3090, RTX 4090, A10G, L4, V100 32GB).

---

## 1. Supported Model Architectures

| Architecture | Model Key | Type | Default Resolution | 24GB VRAM Optimal Batch | Key Architectural Advantage |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **YOLO11 Small** | `yolo11s` | Single-stage | 640px | **32** | Ultra-fast edge baseline, high FPS |
| **YOLO11 Medium** | `yolo11m` | Single-stage | 640px | **32** | Balanced speed & mAP for production |
| **YOLO11 Large** | `yolo11l` | Single-stage | 640px | **24** | Deep representation for occluded waste |
| **YOLO11 Extra-Large** | `yolo11x` | Single-stage | 640px | **16** | Highest mAP single-stage detector |
| **YOLO11x High-Res** | `yolo11x-highres` | Single-stage | **1024px** | **8** | Unmatched accuracy on tiny items (caps, batteries, needles) |
| **Baidu RT-DETR Large** | `rtdetr-l` | Transformer | 640px | **16** | End-to-end NMS-free Vision Transformer |
| **Baidu RT-DETR X-Large** | `rtdetr-x` | Transformer | 640px | **12** | Heavyweight cross-scale attention fusion |
| **YOLOv10 Extra-Large** | `yolov10x` | Single-stage | 640px | **16** | NMS-free dual assignment training |
| **YOLOv9 Extended** | `yolov9e` | Single-stage | 640px | **16** | Programmable Gradient Information (PGI) |
| **Faster R-CNN** | `faster_rcnn` | Two-stage | 640px | **8** | Traditional anchor-based research baseline |

---

## 2. Quick Start Commands

### Train Individual Models

```bash
# YOLO11 Extra-Large (SOTA single-stage)
python scripts/train_models.py --model yolo11x --epochs 100 --batch 16

# RT-DETR Large (Real-Time Vision Transformer)
python scripts/train_models.py --model rtdetr-l --epochs 100 --batch 16

# YOLO11x at High Resolution (1024px for tiny objects)
python scripts/train_models.py --model yolo11x-highres --imgsz 1024 --batch 8

# YOLOv10 Extra-Large (NMS-free)
python scripts/train_models.py --model yolov10x --epochs 100 --batch 16

# YOLOv9 Extended (PGI GELAN)
python scripts/train_models.py --model yolov9e --epochs 100 --batch 16

# Torchvision Faster R-CNN (ResNet-50-FPN-v2 Two-stage baseline)
python scripts/train_faster_rcnn.py --epochs 40 --batch 8
```

### Run Batch Benchmarks

#### Linux / Cloud Instances (RunPod, Lambda, Colab, Vast.ai):
```bash
# Quick Benchmark (Top 3 diverse SOTA models: YOLO11x, RT-DETR-l, YOLOv10x)
bash scripts/run_all_models.sh --quick-benchmark

# Full Benchmark (All 9 architectures sequentially + comparison report)
bash scripts/run_all_models.sh --full-benchmark --epochs 100
```

#### Windows Workstations (PowerShell):
```powershell
# Quick Benchmark
.\scripts\run_all_models.ps1 -QuickBenchmark

# Full Benchmark
.\scripts\run_all_models.ps1 -FullBenchmark -Epochs 100
```

---

## 3. Custom Dataset Location

If your dataset is extracted in a custom directory on your remote machine:

```bash
python scripts/train_models.py \
  --model yolo11x \
  --data /path/to/your/Dataset/data.yaml \
  --epochs 100
```

---

## 4. Benchmark Comparator Report

Once training finishes, generate or update the consolidated comparative tables anytime:

```bash
python scripts/benchmark_comparator.py
```

This automatically outputs:
1. **Markdown Report:** `Summaries/benchmark_comparison.md` (overall rankings, mAP@50, mAP@50-95, and 8-class breakdowns)
2. **CSV Table:** `Summaries/benchmark_comparison.csv`
