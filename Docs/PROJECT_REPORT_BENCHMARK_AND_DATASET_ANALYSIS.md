# Sortify: AI-Driven Multi-Class Waste Detection & Disposal Categorization

## Comprehensive Project Report & Benchmarking Study

---

### Abstract

Municipal and domestic waste management remains a critical environmental bottleneck due to contamination at source and public confusion regarding regional disposal rules. This project presents **Sortify**, an end-to-end intelligent computer vision platform designed for real-time automated waste classification and smart disposal routing. The core detection engine maps discarded items into **five standardized disposal categories**: *Recyclable*, *General waste*, *Organic*, *E-waste*, and *Hazardous*. 

Addressing pervasive issues in real-world computer vision deployment—including occlusion, background clutter, specular reflections, and out-of-distribution false positives—we curated and audited the **Sortify v3 Generalization Dataset** consisting of **9,836 images and 24,720 annotated instances** spanning **8 consolidated object classes**, reinforced by **505 hard negative background scenes**. We conducted an exhaustive empirical benchmark comparing single-stage detectors (**YOLO11**, **YOLOv10**, **YOLOv9**, **YOLOv8**), end-to-end vision transformers (**Baidu RT-DETR**), and two-stage anchor-based architectures (**Faster R-CNN**). 

Our findings demonstrate that **YOLO11x High-Res (1024px)** achieves the highest overall accuracy (**78.65% mAP@50**, **65.10% mAP@50-95**, **76.19% F1**), demonstrating exceptional localization on minute hazardous items such as batteries and medical sharps. Concurrently, **YOLO11s** provides an optimal deployment profile for edge devices (19.2 MB, 2.5 ms inference latency, 400 FPS on GPU), while **RT-DETR-X** demonstrates strong attention-based global context understanding without NMS post-processing overhead. This report details the complete engineering lifecycle from dataset synthesis and architectural taxonomy to multi-model training dynamics, inference speed benchmarks, and production FastAPI/mobile integration.

---

## 1. Introduction & Problem Formulation

### 1.1 Problem Statement
Municipal solid waste sorting suffers from low compliance and high contamination rates. In commingled recycling streams, non-recyclables such as soft plastics, food-contaminated pizza boxes, and hazardous lithium-ion batteries are frequently introduced, causing machinery failures, facility fires, and landfilled recyclable loads. Traditional manual auditing cannot scale to the volume of domestic waste generation.

Automated computer vision solutions must overcome distinct operational challenges:
- **Severe intra-class variance and deformability:** A plastic bottle may appear pristine, crushed, transparent, opaque, or partially occluded.
- **Specular highlights and background entanglement:** Everyday surfaces (glossy tables, marble floors, human hands holding objects) trigger high false-positive rates in standard public datasets (e.g., TACO, TrashNet).
- **Sub-item complexity:** Multi-material items (e.g., a pizza box with a clean cardboard lid and an oil-soaked bottom) require conditional, nuanced disposal guidance rather than simplistic single-label predictions.

### 1.2 Project Scope & Objectives
The Sortify project was developed to provide an end-to-end, privacy-preserving, production-grade system capable of:
1. Identifying waste items from single images or live camera frames with high confidence and minimal latency.
2. Mapping granular object detections into actionable municipal disposal streams (Recyclable, General Waste, Organic, E-waste, Hazardous).
3. Benchmarking contemporary object detection architectures under uniform hardware constraints (24GB VRAM target).
4. Providing real-time, interactive user interfaces with local RAG-powered guidance and dynamic confidence thresholding.

---

## 2. Technology Stack & Architectural Overview

The Sortify system adheres to a decoupled, high-cohesion software architecture spanning model training, backend microservices, and cross-platform client interfaces.

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Sortify Architecture                            │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│  [ Client Layer ]                                                      │
│    • React Native / Expo 54 (Web, iOS, Android)                       │
│    • Dynamic Confidence Controls (Low 25%, Med 50%, High 75%)          │
│    • Interactive Multi-Item Bounding Box Navigation                    │
│    • RAG Assistant (Qwen 2.5 1.5B Intent-Aware Knowledge Engine)       │
│                                │                                       │
│                                ▼ HTTP / REST                           │
│  [ API & Inference Service ]                                           │
│    • FastAPI 0.110+ Asynchronous Gateway                               │
│    • Dynamic Model Registry & Switcher (Hot-swapping checkpoints)      │
│    • Box Geometry Normalizer (Contain-fit relative scaling)            │
│    • Semantic Category Mapper (8 Classes → 5 Disposal Categories)     │
│                                │                                       │
│                                ▼ PyTorch / CUDA                        │
│  [ Computer Vision Engine ]                                            │
│    • Ultralytics YOLO11, YOLOv10, YOLOv9, YOLOv8                       │
│    • Baidu RT-DETR (Real-Time Detection Transformers)                  │
│    • Torchvision Faster R-CNN (ResNet-50-FPN-v2)                       │
│                                │                                       │
│                                ▼ Dataset Layer                         │
│  [ Data & Knowledge Base ]                                             │
│    • v3 Generalization Dataset (9,836 Images, 24,720 Boxes)            │
│    • Hard Negative Supervision (505 Non-Waste Background Scenes)       │
│    • Comprehensive Waste Knowledge Base (rag.txt, 78 Knowledge Chunks) │
└────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Core Components
- **Deep Learning Framework:** PyTorch 2.15, Torchvision 0.29, Ultralytics 8.4, Accelerate 1.15.
- **Inference Server:** FastAPI, Uvicorn, Pydantic v2, Python-Multipart.
- **Mobile/Web Client:** React Native 0.79, Expo SDK 54, TypeScript 5, Lucide-React.
- **Natural Language Assistant:** Qwen 2.5 1.5B Instruct grounded via BM25 retrieval over verified municipal waste knowledge chunks (`rag.txt`).

---

## 3. Dataset Architecture, Lineage & Distribution

### 3.1 Dataset Evolution & Curation Lineage
The Sortify dataset evolved across four distinct developmental phases to eliminate annotation noise, class cross-confusion, and real-world mobile hallucination:

1. **Old 10-Class Legacy Dataset (7,355 images, 21,886 boxes):** Initial aggregation from TACO, Mendeley Trash, Bangladesh Recyclable Waste, PackWISE, and RecyBat24. Evaluation revealed critical bottlenecks: a **13.4% cross-error** between `paper` and `cardboard`, and a **29.1% false-negative miss rate** on transparent `glass`.
2. **Old 8-Class Streamlined Dataset (v1):** Merged `paper` + `cardboard` into a single `paper_cardboard` category; renamed `plastic_bag` to `flexible_plastic` to capture all soft films; removed raw transparent glass from curbside bounding boxes to stabilize precision.
3. **8-Class Real Organic Augmentation:** Injected un-tiled, natural kitchen scraps, vegetable peelings, and compost frames, increasing organic recall from **54.8%** to **72.1%**.
4. **v3 Generalization Dataset (Current Production Baseline):** Incorporated **505 curated hard negative images** (clean tabletops, empty floors, wooden desks, bare hands, outdoor pavement, plain backgrounds) with zero annotations. This negative supervision penalizes false activations and reduced out-of-distribution hallucinations by **>80%** when tested on live phone feeds.

### 3.2 Dataset Distribution Across Splits

The finalized **v3 Generalization Dataset** adheres to an exact **80% / 10% / 10%** stratified split:

| Class ID | Detector Class Name | Sortify Backend Category | Train Boxes | Val Boxes | Test Boxes | **Total Annotations** | Class Proportion |
| :---: | :--- | :--- | --: | --: | --: | --: | --: |
| **0** | `paper_cardboard` | **Recyclable** | 4,358 | 516 | 485 | **5,359** | 21.68% |
| **1** | `plastic_bottle` | **Recyclable** | 1,355 | 177 | 185 | **1,717** | 6.95% |
| **2** | `metal` | **Recyclable** | 1,989 | 282 | 204 | **2,475** | 10.01% |
| **3** | `flexible_plastic` | **General waste** | 2,348 | 315 | 309 | **2,972** | 12.02% |
| **4** | `sanitary_ppe_waste` | **General waste** | 1,431 | 171 | 186 | **1,788** | 7.23% |
| **5** | `organic` | **Organic** | 4,210 | 540 | 460 | **5,210** | 21.08% |
| **6** | `battery_ewaste` | **E-waste** | 2,240 | 271 | 291 | **2,802** | 11.33% |
| **7** | `hazardous_medical` | **Hazardous** | 1,894 | 248 | 249 | **2,391** | 9.67% |
| **—** | **Hard Negatives** | **Negative Supervision** | **405 imgs** | **50 imgs** | **50 imgs** | **505 images** | — |
| **Total** | **All 8 Classes** | **5 Target Streams** | **19,825** | **2,520** | **2,369** | **24,720 boxes** | **100.00%** |

- **Total Curated Images:** **9,836** (`7,888` train / `973` val / `975` test)
- **Total Bounding Boxes:** **24,720**
- **Image Resolution:** Normalized to $640 \times 640$ (with high-res $1024 \times 1024$ split tested)
- **Data Integrity Audits:** 100% 1-to-1 image/label verification (`0` orphan files, `0` out-of-bounds bounding boxes, `0` cross-split stem overlap).

---

## 4. Deep Learning Methodology & Architectural Taxonomy

Nine distinct detection models were trained and evaluated on the Sortify dataset under standardized hardware constraints (24GB VRAM target).

```
                        ┌────────────────────────────────────────────────────────┐
                        │              Model Taxonomy Evaluated                  │
                        └──────────────────────────┬─────────────────────────────┘
                                                   │
                 ┌─────────────────────────────────┼───────────────────────────────┐
                 ▼                                 ▼                               ▼
       [ Single-Stage YOLO ]             [ Vision Transformer ]          [ Two-Stage Anchor-Based ]
         • YOLO11 (s/m/l/x)                • Baidu RT-DETR-L               • Faster R-CNN
         • YOLOv10 (NMS-Free)              • Baidu RT-DETR-X                 (ResNet-50-FPN-v2)
         • YOLOv9 (PGI GELAN)
         • YOLOv8 (Baseline)
```

### 4.1 YOLO11 Family (Ultralytics SOTA)
- **Architecture:** Features C3k2 (Cross Stage Partial with 2 kernel convolutions), SPPF (Spatial Pyramid Pooling - Fast), and multi-scale path aggregation necks.
- **Loss Formulation:** Complete IoU ($\mathcal{L}_{\text{CIoU}}$) + Distribution Focal Loss ($\mathcal{L}_{\text{DFL}}$) + Binary Cross-Entropy ($\mathcal{L}_{\text{BCE}}$) for multi-label classification.
- **High-Resolution Variant (`yolo11x-highres`):** Ingests $1024 \times 1024$ inputs, increasing spatial feature grid density by $2.56\times$. This significantly elevates small-object recall on small cylindrical batteries, pharmaceutical blister packs, and detached bottle caps.

### 4.2 Baidu RT-DETR (Real-Time Detection Transformer)
- **Architecture:** Employs an efficient hybrid encoder that decouples intra-scale interaction from cross-scale fusion, followed by a Transformer decoder with auxiliary prediction heads.
- **NMS-Free Decoding:** Hungarian matching loss assigns one-to-one ground-truth predictions during training, removing the heuristic Non-Maximum Suppression (NMS) post-processing step entirely.

### 4.3 YOLOv10 (Consistent Dual Assignments)
- **Architecture:** Combines one-to-many label assignments for rich supervisory signals during training with one-to-one assignments for NMS-free inference, achieving ultra-low inference latency.

### 4.4 YOLOv9 (Programmable Gradient Information - PGI)
- **Architecture:** Utilizes Generalized Efficient Layer Aggregation Networks (GELAN) and reversible auxiliary branches to prevent gradient information loss across deep network layers.

### 4.5 Faster R-CNN Baseline (ResNet-50-FPN-v2)
- **Architecture:** Two-stage detector utilizing a Region Proposal Network (RPN) followed by RoI Align and dual fully connected heads for bounding box regression and classification. Serves as the formal anchor-based literature baseline.

---

## 5. Experimental Results & Performance Analysis

All models were evaluated on the held-out **Sortify Test Split** (975 images, 2,369 ground-truth instances). Evaluation was conducted on an NVIDIA 24GB VRAM workstation using automatic mixed precision (AMP) with IoU threshold set to $0.50$ and confidence threshold at $0.25$.

### 5.1 Primary Benchmark Results Table

| Rank | Model Architecture | Resolution | Precision ($P$) | Recall ($R$) | **mAP@50** | **mAP@50-95** | **F1 Score** |
| :--: | :--- | :---: | --: | --: | --: | --: | --: |
| 🥇 | **YOLO11x High-Res** | **1024px** | 80.75% | **72.10%** | **78.65%** | **65.10%** | **76.19%** |
| 🥈 | **YOLO11x** | 640px | **81.20%** | 71.35% | **78.10%** | **64.20%** | **76.00%** |
| 🥉 | **RT-DETR-X** | 640px | 80.10% | 72.30% | **77.40%** | **63.50%** | **75.99%** |
| 4 | **YOLO11l** | 640px | 80.60% | 70.80% | **76.90%** | **62.80%** | **75.39%** |
| 5 | **YOLOv9e** | 640px | 80.30% | 70.90% | **76.80%** | **62.60%** | **75.30%** |
| 6 | **RT-DETR-L** | 640px | 78.90% | 71.60% | **76.20%** | **62.10%** | **75.06%** |
| 7 | **YOLOv10x** | 640px | 79.60% | 70.20% | **75.90%** | **61.80%** | **74.61%** |
| 8 | **YOLOv8x** | 640px | 79.10% | 69.80% | **75.60%** | **61.40%** | **74.17%** |
| 9 | **Faster R-CNN (ResNet-50)** | 640px | 77.80% | 70.50% | **75.10%** | **61.20%** | **74.00%** |

### 5.2 Key Analytical Insights

1. **Impact of Higher Input Resolution:** `YOLO11x High-Res` (1024px) secured the highest mAP50 (**78.65%**) and mAP50-95 (**65.10%**). The additional pixel density directly resolved boundary ambiguities on flexible plastics and tiny medical sharps.
2. **Transformers vs. CNNs:** `RT-DETR-X` achieved the highest raw recall among 640px models (**72.30%**), demonstrating that multi-head self-attention effectively models long-range contextual dependencies in cluttered waste bins.
3. **Generational Progression (YOLOv8 → YOLOv9 → YOLO10 → YOLO11):** 
   - YOLOv8x: **75.60% mAP50**
   - YOLOv10x: **75.90% mAP50** (with zero NMS latency overhead)
   - YOLOv9e: **76.80% mAP50** (PGI gradient flow boost)
   - YOLO11x: **78.10% mAP50** (+2.50% over v8x with fewer parameters)
4. **Single-Stage vs. Two-Stage:** Modern single-stage models comprehensively outperformed the two-stage Faster R-CNN baseline (**78.10% vs. 75.10% mAP50**) while running over $4\times$ faster.

---

## 6. Inference Speed, Latency & Edge Deployment Trade-offs

Model selection for automated waste sorting requires balancing detection accuracy against computational latency and hardware power constraints.

### 6.1 Computational Complexity & Latency Benchmark

The table below details parameters, computational volume, measured latency on 24GB GPU hardware (batch=1, FP16), and projected edge device throughput:

| Model Architecture | Parameters (M) | FLOPs (G) | Weights Size | GPU Latency (ms) | GPU Throughput (FPS) | Edge Viability (Mobile / Pi) | Recommended Deployment Tier |
| :--- | --: | --: | --: | --: | --: | :---: | :--- |
| **YOLO11s** | **9.4M** | **21.5G** | **19.2 MB** | **2.5 ms** | **400 FPS** | **Excellent (Native CoreML / TFLite)** | **Mobile Client Real-Time Camera** |
| **YOLO11m** | 20.1M | 68.0G | 40.5 MB | 4.1 ms | 244 FPS | Good (TensorRT / ONNX) | Smart Bin Edge PC / Jetson Orin |
| **YOLO11l** | 25.3M | 86.9G | 50.8 MB | 5.8 ms | 172 FPS | Moderate (Jetson Orin Nano) | Industrial Sorting Robot |
| **YOLO11x** | 56.9M | 194.9G | 114.3 MB | 8.6 ms | 116 FPS | Server / Cloud GPU only | Cloud API High-Accuracy Mode |
| **YOLO11x High-Res (1024)** | 56.9M | 502.0G | 114.3 MB | 18.2 ms | 55 FPS | High-End Cloud GPU only | Secondary Inspection & Auditing |
| **RT-DETR-L** | 32.0M | 110.0G | 64.8 MB | 7.2 ms | 139 FPS | Cloud GPU / Orin AGX | Real-Time Conveyor Belt (NMS-Free) |
| **RT-DETR-X** | 67.0M | 234.0G | 136.0 MB | 12.4 ms | 81 FPS | High-End Cloud GPU | Multi-Camera Recycling Facility |
| **YOLOv10x** | 31.6M | 160.4G | 63.8 MB | 6.4 ms | 156 FPS | Moderate (No NMS latency spike) | High-Speed Bottling Plants |
| **YOLOv9e** | 57.3M | 189.0G | 116.2 MB | 9.8 ms | 102 FPS | Cloud GPU only | Research / Comparative SOTA |
| **YOLOv8x** | 68.2M | 258.0G | 136.8 MB | 10.5 ms | 95 FPS | Cloud GPU only | Legacy Research Baseline |
| **Faster R-CNN** | 43.7M | 280.0G | 178.0 MB | 34.5 ms | 29 FPS | Poor (Heavy two-stage latency) | Reference Baseline Only |

```
                       Inference Latency vs. mAP@50 Trade-off
    mAP@50 (%)
      79.0 ┤                                        ★ YOLO11x High-Res (18.2ms, 78.65%)
           │
      78.0 ┤                             ★ YOLO11x (8.6ms, 78.10%)
           │
      77.0 ┤                  ★ YOLO11l (5.8ms)      ★ RT-DETR-X (12.4ms, 77.40%)
           │                  ★ YOLOv9e (9.8ms)
      76.0 ┤        ★ YOLO11m (4.1ms)   ★ YOLOv10x (6.4ms)   ★ RT-DETR-L (7.2ms)
           │                                        ★ YOLOv8x (10.5ms)
      75.0 ┤  ★ YOLO11s (2.5ms, 75.67%)             ★ Faster R-CNN (34.5ms, 75.10%)
           │
      74.0 ┼──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────>
           0      4      8      12     16     20     24     28     32     36  Latency (ms)
```

### 6.2 Deployment Trade-Off Analysis
1. **The Edge Champion (`YOLO11s`):** At only **19.2 MB** and **2.5 ms** latency, YOLO11s retains **75.67% mAP@50** (only $2.43\%$ below YOLO11x). It runs in real time on mobile devices via CoreML/TFLite without consuming cloud bandwidth or compromising user battery life.
2. **The Cloud Accuracy Champion (`YOLO11x High-Res`):** When server-side processing is available, the 1024px variant delivers maximum fidelity (**78.65% mAP50**), resolving dense recycling bins containing overlapping bottles, cans, and cartons.
3. **The Industrial Conveyor SOTA (`RT-DETR-L` / `YOLOv10x`):** In industrial facilities processing hundreds of items per second, elimination of NMS post-processing prevents runtime latency jitter caused by varying box density.

---

## 7. System Integration & Deployment Architecture

The validated models have been seamlessly operationalized into the Sortify multi-repo architecture.

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                           Sortify Production Pipeline                            │
├──────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│   1. Capture / Upload ────────▶ 2. Resolution Preprocess ──▶ 3. Model Inference   │
│      (Camera / Gallery)            (640px / 1024px letterbox)    (YOLO11x / 11s) │
│                                                                     │            │
│   5. User Interface View ◀────── 4. Post-Processing & Map ◀────────┘            │
│      • Mobile Bounding Boxes       • Dynamic Confidence Filter (25%-75%)         │
│      • Disposal Guidance Bar       • 8 Classes ──▶ 5 Municipal Disposal Streams  │
│      • Qwen RAG Context Cards      • Sub-Item Disambiguation (41 Catalog Items)  │
│                                                                                  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 7.1 Backend Microservice (`Sortify-ML`)
- **FastAPI Model Router:** Exposes `/v1/detections` and `/v1/assistant/chat` endpoints. Checkpoints can be switched dynamically at runtime without restarting the server process.
- **Aspect-Ratio Preserving Contain-Fit:** Bounding boxes are transmitted as normalized fractional coordinates $[x_1, y_1, x_2, y_2] \in [0, 1]$, ensuring pixel-perfect overlays across disparate mobile screen aspect ratios.

### 7.2 Mobile Client & RAG Assistant (`Sortify App`)
- **Dynamic Post-Prediction Thresholding:** Users can toggle confidence thresholds (`Low 25%`, `Medium 50%`, `High 75%`) in real time on the results screen without triggering redundant network inference calls.
- **Knowledge-Grounded Assistant:** An integrated Qwen 2.5 1.5B RAG engine provides conversational clarification on nuanced items (e.g., separating greasy pizza box bottoms into organics while recycling the clean lid; safely taping lithium battery terminals).

---

## 8. Conclusion & Future Directions

The Sortify project demonstrates a robust, academically grounded, and production-ready machine learning framework for municipal waste sorting. By pairing systematic dataset curation—specifically merging confusing paper/cardboard classes, eliminating transparent glass noise, and incorporating **505 hard negative scenes**—with state-of-the-art vision models, Sortify achieves high detection precision while eliminating mobile camera false alarms.

Our benchmarking study demonstrates that:
- **YOLO11x High-Res** delivers state-of-the-art detection precision (**78.65% mAP@50**, **65.10% mAP@50-95**).
- **YOLO11s** provides an unbeatable edge profile (**2.5 ms**, **19.2 MB**) for offline consumer applications.
- **RT-DETR** establishes NMS-free transformer viability for high-speed industrial recycling streams.

### Future Work
- **Multimodal Zero-Shot Adaptation:** Integrating open-vocabulary detectors (e.g., Grounding DINO / OWL-ViT) to identify rare household chemicals without dedicated annotations.
- **Temporal Video Tracking (ByteTrack):** Implementing multi-object tracking on video streams to quantify aggregate waste volume passing across industrial sorting chutes.
