<#
.SYNOPSIS
  Sortify-ML: Windows Multi-Model Benchmarking Runner (24GB VRAM).

.DESCRIPTION
  Trains and benchmarks diverse object detectors on a 24GB VRAM GPU:
  - YOLO11: yolo11s, yolo11m, yolo11l, yolo11x, yolo11x-highres (1024px)
  - RT-DETR: rtdetr-l, rtdetr-x
  - YOLOv10: yolov10x
  - YOLOv9: yolov9e
  - Faster R-CNN: ResNet-50-FPN-v2

.EXAMPLE
  .\run_all_models.ps1 -QuickBenchmark
  .\run_all_models.ps1 -FullBenchmark -Epochs 100 -Data "C:\path\to\Dataset\data.yaml"
#>

param (
  [string]$Data = "Dataset/data.yaml",
  [int]$Epochs = 100,
  [string]$Project = "runs",
  [string]$Device = "0",
  [switch]$QuickBenchmark,
  [switch]$FullBenchmark
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir

Write-Host "================================================================================" -ForegroundColor Green
Write-Host "SORTIFY-ML: WINDOWS MULTI-MODEL BENCHMARKING (24GB VRAM TARGET)" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
Write-Host "Dataset YAML:   $Data"
Write-Host "Epochs:         $Epochs"
Write-Host "Project Output: $Project"
Write-Host "Device:         $Device"
Write-Host "================================================================================"

function Run-Model {
  param (
    [string]$ModelKey,
    [int]$Batch,
    [int]$ImgSz = 640
  )
  Write-Host "`n>>> [Training] Model: $ModelKey | Batch: $Batch | ImgSz: $ImgSz" -ForegroundColor Cyan
  python "$ScriptDir\train_models.py" `
    --model $ModelKey `
    --data $Data `
    --epochs $Epochs `
    --batch $Batch `
    --imgsz $ImgSz `
    --device $Device `
    --project $Project
}

function Run-FasterRCNN {
  param (
    [int]$Batch = 8
  )
  $DatasetFolder = Split-Path -Parent $Data
  Write-Host "`n>>> [Training] Model: Faster R-CNN (ResNet-50-FPN-v2) | Batch: $Batch" -ForegroundColor Cyan
  python "$ScriptDir\train_faster_rcnn.py" `
    --data $DatasetFolder `
    --epochs 40 `
    --batch $Batch
}

if ($FullBenchmark) {
  Write-Host "Executing Full Benchmark Suite (9 Model Architectures)..." -ForegroundColor Yellow
  Run-Model "yolo11m" 32 640
  Run-Model "yolo11l" 24 640
  Run-Model "yolo11x" 16 640
  Run-Model "yolo11x-highres" 8 1024
  Run-Model "rtdetr-l" 16 640
  Run-Model "rtdetr-x" 12 640
  Run-Model "yolov10x" 16 640
  Run-Model "yolov9e" 16 640
  Run-FasterRCNN 8
} else {
  Write-Host "Executing Quick Benchmark (Top 3 SOTA Architectures)..." -ForegroundColor Yellow
  Run-Model "yolo11x" 16 640
  Run-Model "rtdetr-l" 16 640
  Run-Model "yolov10x" 16 640
}

Write-Host "`n================================================================================" -ForegroundColor Green
Write-Host "GENERATING CONSOLIDATED BENCHMARK REPORT" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
python "$ScriptDir\benchmark_comparator.py" `
  --runs-dirs "$Project" "$RootDir\YOLOv11\runs" `
  --output-md "$RootDir\Summaries\benchmark_comparison.md" `
  --output-csv "$RootDir\Summaries\benchmark_comparison.csv"

Write-Host "Benchmarking completed successfully! Results written to Summaries\benchmark_comparison.md" -ForegroundColor Green
