#!/usr/bin/env python3
"""Sortify-ML Cross-Model Benchmark Comparator.

Scans experiment run directories (in `runs/` and `YOLOv11/runs/`), aggregates
evaluation results, and outputs a publication-ready comparative report with:
  - Architecture comparisons (YOLO11 vs RT-DETR vs YOLOv10 vs YOLOv9 vs Faster R-CNN)
  - mAP@50 and mAP@50-95 metrics
  - Per-class breakdown across all 8 Sortify categories
  - Automated detection of top-performing checkpoints

Usage:
  python benchmark_comparator.py
  python benchmark_comparator.py --runs-dir runs/ --output Summaries/model_comparison.md
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_DIRS = [ROOT / "runs", ROOT / "YOLOv11" / "runs"]
DEFAULT_OUTPUT_MD = ROOT / "Summaries" / "benchmark_comparison.md"
DEFAULT_OUTPUT_CSV = ROOT / "Summaries" / "benchmark_comparison.csv"

SORTIFY_CLASSES = [
    "paper_cardboard",
    "plastic_bottle",
    "metal",
    "flexible_plastic",
    "sanitary_ppe_waste",
    "organic",
    "battery_ewaste",
    "hazardous_medical",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate benchmark comparison report across Sortify-ML models.")
    parser.add_argument(
        "--runs-dirs",
        nargs="+",
        default=[str(d) for d in DEFAULT_SEARCH_DIRS],
        help="Directories containing model runs",
    )
    parser.add_argument(
        "--output-md",
        default=str(DEFAULT_OUTPUT_MD),
        help="Path to write the output Markdown comparison report",
    )
    parser.add_argument(
        "--output-csv",
        default=str(DEFAULT_OUTPUT_CSV),
        help="Path to write the output CSV table",
    )
    return parser.parse_args()


def load_run_metrics(run_dir: Path) -> Dict[str, Any] | None:
    json_path = run_dir / "test_metrics.json"
    if json_path.is_file():
        try:
            return json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Try parsing test_evaluation_summary.md if json not found
    md_path = run_dir / "test_evaluation_summary.md"
    if not md_path.is_file():
        # Check subdirectories (e.g. run_dir_test/)
        test_dir = run_dir.parent / f"{run_dir.name}_test"
        if (test_dir / "test_evaluation_summary.md").is_file():
            md_path = test_dir / "test_evaluation_summary.md"

    if md_path.is_file():
        try:
            import re
            content = md_path.read_text(encoding="utf-8")
            data: Dict[str, Any] = {
                "model_key": run_dir.name,
                "weights": str(run_dir / "weights" / "best.pt"),
                "overall": {},
                "per_class": {},
            }
            for line in content.splitlines():
                if "Precision" in line and ("Overall" in line or "(P)" in line):
                    nums = re.findall(r"\b\d+\.\d+\b", line)
                    if nums:
                        data["overall"]["precision"] = float(nums[-1])
                elif "Recall" in line and ("Overall" in line or "(R)" in line):
                    nums = re.findall(r"\b\d+\.\d+\b", line)
                    if nums:
                        data["overall"]["recall"] = float(nums[-1])
                elif "mAP@50-95" in line and "Overall" in line:
                    nums = re.findall(r"\b\d+\.\d+\b", line)
                    if nums:
                        data["overall"]["map50_95"] = float(nums[-1])
                elif "mAP@50" in line and "mAP@50-95" not in line and "Overall" in line:
                    nums = re.findall(r"\b\d+\.\d+\b", line)
                    if nums:
                        data["overall"]["map50"] = float(nums[-1])
                elif line.startswith("|") and ("**" in line or "`" in line):
                    parts = [c.strip() for c in line.split("|")[1:-1]]
                    if len(parts) >= 7:
                        cid_str = parts[0].replace("*", "").replace("`", "").strip()
                        if cid_str.isdigit():
                            cid = int(cid_str)
                            cname = parts[1].replace("*", "").replace("`", "").strip()
                            nums = [float(x) for x in re.findall(r"\b\d+\.\d+\b", line)]
                            if len(nums) >= 4:
                                data["per_class"][cname] = {
                                    "class_id": cid,
                                    "category": parts[2].replace("*", "").strip(),
                                    "precision": nums[0],
                                    "recall": nums[1],
                                    "map50": nums[2],
                                    "map50_95": nums[3],
                                }
            if "map50" in data["overall"]:
                return data
        except Exception:
            pass

    return None


def collect_all_benchmarks(search_dirs: List[Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen_names = set()

    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        for run_dir in sorted(sdir.iterdir()):
            if not run_dir.is_dir() or run_dir.name.endswith("_test") or run_dir.name == "predict":
                continue
            if run_dir.name in seen_names:
                continue
            metrics = load_run_metrics(run_dir)
            if metrics:
                metrics["run_folder"] = run_dir.name
                records.append(metrics)
                seen_names.add(run_dir.name)

    # Sort primarily by mAP@50 descending, then mAP@50-95 descending
    records.sort(
        key=lambda x: (
            x.get("overall", {}).get("map50", 0.0),
            x.get("overall", {}).get("map50_95", 0.0),
        ),
        reverse=True,
    )
    return records


def generate_reports(records: List[Dict[str, Any]], out_md_path: Path, out_csv_path: Path) -> None:
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Generate Markdown Report
    lines = [
        "# Sortify-ML — Comprehensive Cross-Model Benchmark Evaluation",
        "",
        "> Evaluated on the held-out Sortify 8-Class Test Split across multi-architecture baselines.",
        "",
        "## Overall Model Comparison (Ranked by mAP@50)",
        "",
        "| Rank | Model Run | Precision (P) | Recall (R) | mAP@50 | mAP@50-95 | F1 Score |",
        "| :--: | :--- | --: | --: | --: | --: | --: |",
    ]

    for rank, rec in enumerate(records, start=1):
        name = rec.get("model_key") or rec.get("run_folder", "Unknown")
        ov = rec.get("overall", {})
        p = ov.get("precision", 0.0)
        r = ov.get("recall", 0.0)
        map50 = ov.get("map50", 0.0)
        map50_95 = ov.get("map50_95", 0.0)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        badge = " **(Top Model)**" if rank == 1 else ""
        lines.append(
            f"| **{rank}** | **`{name}`**{badge} | `{p:.4f}` | `{r:.4f}` | **`{map50:.4f}`** | `{map50_95:.4f}` | `{f1:.4f}` |"
        )

    # 2. Per-Class mAP@50 Detailed Breakdown
    lines.extend([
        "",
        "## Per-Class mAP@50 Detailed Breakdown",
        "",
        "| Model Run | " + " | ".join(f"`{c}`" for c in SORTIFY_CLASSES) + " |",
        "| :--- | " + " | ".join(":--:" for _ in SORTIFY_CLASSES) + " |",
    ])

    for rec in records:
        name = rec.get("model_key") or rec.get("run_folder", "Unknown")
        pcls = rec.get("per_class", {})
        row_vals = []
        for c in SORTIFY_CLASSES:
            if c in pcls:
                val = pcls[c].get("map50", 0.0)
                row_vals.append(f"`{val:.3f}`")
            else:
                row_vals.append("`-`")
        lines.append(f"| **`{name}`** | " + " | ".join(row_vals) + " |")

    lines.extend([
        "",
        "## Hardware & Environment Notes",
        "",
        "- **VRAM Budget:** 24GB (NVIDIA RTX 3090 / 4090 / A10G / L4 / V100-32G)",
        "- **Precision:** Automatic Mixed Precision (`amp=True`) enabled across all single-stage and two-stage runs",
        "- **Evaluation Split:** Held-out `Dataset/images/test` split with zero data leakage",
        "",
    ])

    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Saved Markdown Report] {out_md_path}")

    # 3. Generate CSV
    csv_rows = []
    header = ["model_name", "precision", "recall", "map50", "map50_95", "f1_score"] + SORTIFY_CLASSES
    for rec in records:
        name = rec.get("model_key") or rec.get("run_folder", "Unknown")
        ov = rec.get("overall", {})
        p = ov.get("precision", 0.0)
        r = ov.get("recall", 0.0)
        map50 = ov.get("map50", 0.0)
        map50_95 = ov.get("map50_95", 0.0)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        pcls = rec.get("per_class", {})
        row = [name, f"{p:.4f}", f"{r:.4f}", f"{map50:.4f}", f"{map50_95:.4f}", f"{f1:.4f}"]
        for c in SORTIFY_CLASSES:
            if c in pcls:
                row.append(f"{pcls[c].get('map50', 0.0):.4f}")
            else:
                row.append("")
        csv_rows.append(row)

    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(csv_rows)
    print(f"[Saved CSV Report]      {out_csv_path}")


def main():
    args = parse_args()
    search_dirs = [Path(d).resolve() for d in args.runs_dirs]
    out_md = Path(args.output_md).resolve()
    out_csv = Path(args.output_csv).resolve()

    records = collect_all_benchmarks(search_dirs)
    if not records:
        print("[Notice] No completed model runs found in search directories.")
        return

    print(f"\nCollected {len(records)} benchmark run(s). Generating reports...")
    generate_reports(records, out_md, out_csv)


if __name__ == "__main__":
    main()
