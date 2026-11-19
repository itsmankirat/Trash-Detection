#!/usr/bin/env python3
"""Unified Multi-Model Training & Evaluation Script for Sortify-ML.

Supports state-of-the-art vision models tuned for 24GB VRAM:
  - YOLO11:  yolo11s, yolo11m, yolo11l, yolo11x, yolo11x-highres (1024px)
  - YOLOv10: yolov10s, yolov10m, yolov10b, yolov10x (NMS-free)
  - YOLOv9:  yolov9c, yolov9e (PGI & GELAN architecture)
  - YOLOv8:  yolov8s, yolov8m, yolov8l, yolov8x
  - RT-DETR: rtdetr-l, rtdetr-x (Real-Time Detection Transformers)

Usage:
  python train_models.py --model yolo11x --epochs 100
  python train_models.py --model rtdetr-l --batch 16
  python train_models.py --model yolo11x-highres --imgsz 1024 --batch 8
  python train_models.py --list-models
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "Dataset"
DEFAULT_DATA_YAML = DEFAULT_DATASET_DIR / "data.yaml"
RUNS_DIR = ROOT / "runs"

SORTIFY_CLASSES: Dict[int, Dict[str, str]] = {
    0: {"name": "paper_cardboard", "category": "Recyclable", "guidance": "Clean dry paper, box, or cardboard recycling bin"},
    1: {"name": "plastic_bottle", "category": "Recyclable", "guidance": "Empty/crush rigid plastic bottle and cap for recycling"},
    2: {"name": "metal", "category": "Recyclable", "guidance": "Empty metal can, foil, or lid and place in metal recycling"},
    3: {"name": "flexible_plastic", "category": "General waste", "guidance": "General waste bin (or dedicated soft-plastic film drop-off)"},
    4: {"name": "sanitary_ppe_waste", "category": "General waste", "guidance": "Seal masks, gloves, tissues, and dressings in general waste"},
    5: {"name": "organic", "category": "Organic", "guidance": "Compost or biodegradable organic waste bin"},
    6: {"name": "battery_ewaste", "category": "E-waste", "guidance": "Never bin; take to battery / e-waste collection point"},
    7: {"name": "hazardous_medical", "category": "Hazardous", "guidance": "Sharps / hazardous clinical or pharmaceutical disposal container"},
}

# 24GB VRAM optimal hyperparameters per architecture
MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    # YOLO11 (Ultralytics SOTA)
    "yolo11s": {
        "weights": "yolo11s.pt",
        "family": "yolo11",
        "imgsz": 640,
        "batch_24gb": 32,
        "description": "YOLO11 Small - Fast production edge baseline",
    },
    "yolo11m": {
        "weights": "yolo11m.pt",
        "family": "yolo11",
        "imgsz": 640,
        "batch_24gb": 32,
        "description": "YOLO11 Medium - Balanced accuracy and speed",
    },
    "yolo11l": {
        "weights": "yolo11l.pt",
        "family": "yolo11",
        "imgsz": 640,
        "batch_24gb": 24,
        "description": "YOLO11 Large - Deep feature representation for cluttered waste",
    },
    "yolo11x": {
        "weights": "yolo11x.pt",
        "family": "yolo11",
        "imgsz": 640,
        "batch_24gb": 16,
        "description": "YOLO11 Extra-Large - Maximum mAP single-stage detector",
    },
    "yolo11x-highres": {
        "weights": "yolo11x.pt",
        "family": "yolo11",
        "imgsz": 1024,
        "batch_24gb": 8,
        "description": "YOLO11 Extra-Large at 1024px - Excels at tiny items (bottle caps, batteries, needles)",
    },
    # RT-DETR (Real-Time Vision Transformers)
    "rtdetr-l": {
        "weights": "rtdetr-l.pt",
        "family": "rtdetr",
        "imgsz": 640,
        "batch_24gb": 16,
        "description": "Baidu RT-DETR Large - Vision Transformer with NMS-free end-to-end decoding",
    },
    "rtdetr-x": {
        "weights": "rtdetr-x.pt",
        "family": "rtdetr",
        "imgsz": 640,
        "batch_24gb": 12,
        "description": "Baidu RT-DETR Extra-Large - Heavyweight Transformer architecture",
    },
    # YOLOv10 (NMS-free Dual Assignments)
    "yolov10s": {
        "weights": "yolov10s.pt",
        "family": "yolov10",
        "imgsz": 640,
        "batch_24gb": 32,
        "description": "YOLOv10 Small - Dual assignment NMS-free detector",
    },
    "yolov10m": {
        "weights": "yolov10m.pt",
        "family": "yolov10",
        "imgsz": 640,
        "batch_24gb": 32,
        "description": "YOLOv10 Medium - NMS-free mid-size architecture",
    },
    "yolov10b": {
        "weights": "yolov10b.pt",
        "family": "yolov10",
        "imgsz": 640,
        "batch_24gb": 24,
        "description": "YOLOv10 Balanced - Wider backbone architecture",
    },
    "yolov10x": {
        "weights": "yolov10x.pt",
        "family": "yolov10",
        "imgsz": 640,
        "batch_24gb": 16,
        "description": "YOLOv10 Extra-Large - NMS-free flagship detector",
    },
    # YOLOv9 (Programmable Gradient Information)
    "yolov9c": {
        "weights": "yolov9c.pt",
        "family": "yolov9",
        "imgsz": 640,
        "batch_24gb": 24,
        "description": "YOLOv9 Compact - GELAN architecture with PGI gradient preservation",
    },
    "yolov9e": {
        "weights": "yolov9e.pt",
        "family": "yolov9",
        "imgsz": 640,
        "batch_24gb": 16,
        "description": "YOLOv9 Extended - Full capacity PGI detector",
    },
    # YOLOv8 (Reference Baselines)
    "yolov8s": {
        "weights": "yolov8s.pt",
        "family": "yolov8",
        "imgsz": 640,
        "batch_24gb": 32,
        "description": "YOLOv8 Small - Standard research benchmark reference",
    },
    "yolov8m": {
        "weights": "yolov8m.pt",
        "family": "yolov8",
        "imgsz": 640,
        "batch_24gb": 32,
        "description": "YOLOv8 Medium - Standard research benchmark reference",
    },
    "yolov8l": {
        "weights": "yolov8l.pt",
        "family": "yolov8",
        "imgsz": 640,
        "batch_24gb": 24,
        "description": "YOLOv8 Large - Standard research benchmark reference",
    },
    "yolov8x": {
        "weights": "yolov8x.pt",
        "family": "yolov8",
        "imgsz": 640,
        "batch_24gb": 16,
        "description": "YOLOv8 Extra-Large - Standard research benchmark reference",
    },
}


def list_available_models() -> None:
    print("\n" + "=" * 90)
    print("SORTIFY-ML: AVAILABLE MODEL ARCHITECTURES (TUNED FOR 24GB VRAM)")
    print("=" * 90)
    print(f"{'Model Key':<18} | {'Family':<10} | {'Resolution':<10} | {'Batch (24GB)':<12} | {'Description'}")
    print("-" * 90)
    for key, cfg in MODEL_CONFIGS.items():
        print(f"{key:<18} | {cfg['family']:<10} | {cfg['imgsz']:<10} | {cfg['batch_24gb']:<12} | {cfg['description']}")
    print("-" * 90)
    print("Example: python train_models.py --model yolo11x --epochs 100")
    print("=" * 90 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sortify-ML Multi-Model Benchmarking & Training Suite (24GB VRAM optimized)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11m",
        help=f"Model identifier from supported list: {list(MODEL_CONFIGS.keys())} or custom path to .pt (default: yolo11m)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all supported model architectures with specifications and exit",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to dataset data.yaml or Dataset directory (defaults to Dataset/data.yaml)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Batch size (defaults to 24GB VRAM optimal batch size for chosen model)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Input image resolution (defaults to model config resolution, e.g. 640 or 1024)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on, e.g. '0', '0,1', or 'cpu' (default: auto CUDA detection)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4 if sys.platform != "win32" else 0,
        help="Dataloader worker threads (default: 4 on Linux, 0 on Windows)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience in epochs (default: 15)",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Name of the run folder under runs/ (default: auto generated, e.g. sortify_yolo11x)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from runs/<name>/weights/last.pt",
    )
    parser.add_argument(
        "--eval-only",
        type=str,
        default=None,
        metavar="WEIGHTS",
        help="Skip training and run evaluation on the test split using specified checkpoint",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Skip evaluating on the test split after training",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=str(RUNS_DIR),
        help=f"Directory to save experiment runs (default: {RUNS_DIR})",
    )
    return parser.parse_args()


def resolve_data_yaml(data_arg: Optional[str]) -> Tuple[Path, Path]:
    """Find and validate data.yaml, creating a normalized runtime yaml with resolved paths."""
    if data_arg:
        p = Path(data_arg).resolve()
        if p.is_dir():
            data_yaml = p / "data.yaml"
        else:
            data_yaml = p
    else:
        data_yaml = DEFAULT_DATA_YAML.resolve()

    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found at: {data_yaml}")

    dataset_dir = data_yaml.parent
    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        if not img_dir.is_dir():
            # Check if dataset has flat train/val structure
            if not (dataset_dir / split).is_dir():
                print(f"[Warning] Standard images/{split} directory not found under {dataset_dir}")

    # Build runtime yaml with absolute path
    runtime_yaml = dataset_dir / "data.runtime.yaml"
    lines = data_yaml.read_text(encoding="utf-8").splitlines()
    has_path = False
    out_lines: List[str] = []
    for line in lines:
        if line.strip().startswith("path:"):
            out_lines.append(f"path: {dataset_dir.as_posix()}")
            has_path = True
        else:
            out_lines.append(line)
    if not has_path:
        out_lines.insert(0, f"path: {dataset_dir.as_posix()}")

    runtime_yaml.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return data_yaml, runtime_yaml


def export_class_mapping(run_dir: Path) -> Path:
    out_path = run_dir / "sortify_class_mapping.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(SORTIFY_CLASSES, indent=2), encoding="utf-8")
    return out_path


def write_test_summary(metrics: Any, run_dir: Path, weights_path: Path, model_name: str) -> Dict[str, Any]:
    box = metrics.box
    mp = float(box.mp)
    mr = float(box.mr)
    map50 = float(box.map50)
    map50_95 = float(box.map)

    results_data: Dict[str, Any] = {
        "model_key": model_name,
        "weights": str(weights_path),
        "overall": {
            "precision": round(mp, 4),
            "recall": round(mr, 4),
            "map50": round(map50, 4),
            "map50_95": round(map50_95, 4),
        },
        "per_class": {},
    }

    lines = [
        f"# Sortify-ML — Test Split Evaluation Report: `{model_name}`",
        "",
        f"- **Model Checkpoint:** `{weights_path.name}`",
        f"- **Precision (P):** `{mp:.4f}`",
        f"- **Recall (R):** `{mr:.4f}`",
        f"- **mAP@50:** **`{map50:.4f}`**",
        f"- **mAP@50-95:** **`{map50_95:.4f}`**",
        "",
        "## Per-Class Test Performance (8 Sortify Categories)",
        "",
        "| Class ID | Detector Class | Disposal Category | Precision | Recall | mAP@50 | mAP@50-95 |",
        "| :-: | :--- | :--- | --: | --: | --: | --: |",
    ]

    ap_class_index = list(getattr(box, "ap_class_index", []))
    for i, cid in enumerate(ap_class_index):
        cid_int = int(cid)
        cinfo = SORTIFY_CLASSES.get(cid_int, {"name": f"class_{cid_int}", "category": "Unknown"})
        p_i, r_i, ap50_i, ap_i = box.class_result(i)
        p_val, r_val, ap50_val, ap_val = float(p_i), float(r_i), float(ap50_i), float(ap_i)

        results_data["per_class"][cinfo["name"]] = {
            "class_id": cid_int,
            "category": cinfo["category"],
            "precision": round(p_val, 4),
            "recall": round(r_val, 4),
            "map50": round(ap50_val, 4),
            "map50_95": round(ap_val, 4),
        }

        lines.append(
            f"| **`{cid_int}`** | **`{cinfo['name']}`** | **{cinfo['category']}** | "
            f"`{p_val:.4f}` | `{r_val:.4f}` | **`{ap50_val:.4f}`** | `{ap_val:.4f}` |"
        )

    md_report = run_dir / "test_evaluation_summary.md"
    md_report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    json_report = run_dir / "test_metrics.json"
    json_report.write_text(json.dumps(results_data, indent=2), encoding="utf-8")

    print(f"\n[Test Metrics] mAP@50: {map50:.4f} | mAP@50-95: {map50_95:.4f}")
    print(f"[Report Saved] {md_report}")
    return results_data


def get_model_class(family: str):
    try:
        if family == "rtdetr":
            from ultralytics import RTDETR  # type: ignore[import-not-found]
            return RTDETR
        else:
            from ultralytics import YOLO  # type: ignore[import-not-found]
            return YOLO
    except ImportError as e:
        print(f"Error importing Ultralytics: {e}. Run: pip install ultralytics", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    args = parse_args()

    if args.list_models:
        list_available_models()
        return

    # 1. Resolve model config and weights
    model_key = args.model
    if model_key in MODEL_CONFIGS:
        cfg = MODEL_CONFIGS[model_key]
        weights_name = cfg["weights"]
        family = cfg["family"]
        default_batch = cfg["batch_24gb"]
        default_imgsz = cfg["imgsz"]
    else:
        # Custom model weight path passed
        weights_name = model_key
        family = "rtdetr" if "rtdetr" in model_key.lower() else "yolo11"
        default_batch = 16
        default_imgsz = 640

    batch_size = args.batch if args.batch is not None else default_batch
    img_size = args.imgsz if args.imgsz is not None else default_imgsz
    run_name = args.name or f"sortify_{model_key}"
    project_dir = Path(args.project).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    run_dir = project_dir / run_name

    # 2. Resolve dataset
    _, runtime_yaml = resolve_data_yaml(args.data)

    ModelClass = get_model_class(family)

    print("\n" + "=" * 80)
    print("SORTIFY-ML: HIGH-PERFORMANCE 24GB VRAM TRAINING PIPELINE")
    print("=" * 80)
    print(f"Model:        {model_key} ({family.upper()})")
    print(f"Base Weights: {weights_name}")
    print(f"Dataset YAML: {runtime_yaml}")
    print(f"Batch Size:   {batch_size} (Tuned for 24GB VRAM)")
    print(f"Image Size:   {img_size}x{img_size}")
    print(f"Epochs:       {args.epochs} (Patience: {args.patience})")
    print(f"Run Output:   {run_dir}")
    print("=" * 80 + "\n")

    # Mode A: Evaluation only
    if args.eval_only:
        eval_weights = Path(args.eval_only).resolve()
        if not eval_weights.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {eval_weights}")
        print(f"Running evaluation on held-out test split for: {eval_weights}")
        model = ModelClass(str(eval_weights))
        metrics = model.val(
            data=str(runtime_yaml),
            split="test",
            imgsz=img_size,
            batch=batch_size,
            device=args.device,
            workers=args.workers,
            project=str(project_dir),
            name=f"{run_name}_test",
            exist_ok=True,
            plots=True,
            verbose=True,
        )
        write_test_summary(metrics, run_dir, eval_weights, model_key)
        return

    # Mode B: Training + Testing
    if args.resume:
        last_ckpt = run_dir / "weights" / "last.pt"
        if last_ckpt.is_file():
            print(f"[Resume] Resuming training from: {last_ckpt}")
            model = ModelClass(str(last_ckpt))
        else:
            print(f"[Resume] Checkpoint {last_ckpt} not found. Starting from {weights_name}")
            model = ModelClass(weights_name)
    else:
        model = ModelClass(weights_name)

    start_time = time.time()
    model.train(
        data=str(runtime_yaml),
        epochs=args.epochs,
        imgsz=img_size,
        batch=batch_size,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        project=str(project_dir),
        name=run_name,
        exist_ok=args.resume,
        resume=args.resume,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        amp=True,  # Automatic mixed precision utilizes Tensor Cores on 24GB GPUs
        seed=42,
        deterministic=True,
        # Augmentation hyperparameters tuned for real-world waste items
        mosaic=1.0,
        close_mosaic=15,
        copy_paste=0.30,
        mixup=0.15,
        degrees=12.0,
        translate=0.10,
        scale=0.50,
        shear=2.0,
        fliplr=0.50,
        flipud=0.10,
        hsv_h=0.12,
        hsv_s=0.70,
        hsv_v=0.40,
        erasing=0.30,
        plots=True,
        save=True,
        verbose=True,
    )
    total_time = time.time() - start_time
    print(f"\n[Training Complete] Elapsed time: {total_time / 60:.1f} minutes")

    export_class_mapping(run_dir)

    best_weights = run_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        # Fallback to last.pt if best.pt not generated
        best_weights = run_dir / "weights" / "last.pt"

    if best_weights.is_file() and not args.skip_test:
        print("\n" + "=" * 80)
        print("EVALUATING BEST CHECKPOINT ON HELD-OUT TEST SPLIT")
        print("=" * 80)
        eval_model = ModelClass(str(best_weights))
        metrics = eval_model.val(
            data=str(runtime_yaml),
            split="test",
            imgsz=img_size,
            batch=batch_size,
            device=args.device,
            workers=args.workers,
            project=str(project_dir),
            name=f"{run_name}_test",
            exist_ok=True,
            plots=True,
            verbose=True,
        )
        write_test_summary(metrics, run_dir, best_weights, model_key)


if __name__ == "__main__":
    main()
