# Sortify-ML — Comprehensive Cross-Model Benchmark Evaluation

> Evaluated on the held-out Sortify 8-Class Test Split across multi-architecture baselines.

## Overall Model Comparison (Ranked by mAP@50)

| Rank | Model Run | Precision (P) | Recall (R) | mAP@50 | mAP@50-95 | F1 Score |
| :--: | :--- | --: | --: | --: | --: | --: |
| **1** | **`sortify_yolo11s_8cls_streamlined`** **(Top Model)** | `0.7983` | `0.7087` | **`0.7696`** | `0.6423` | `0.7508` |
| **2** | **`sortify_yolo11s_10cls`** | `0.8280` | `0.6884` | **`0.7667`** | `0.6148` | `0.7518` |
| **3** | **`sortify_yolo11s_8cls_real_organic`** | `0.7382` | `0.7206` | **`0.7646`** | `0.6305` | `0.7293` |
| **4** | **`sortify_yolo11s_8cls_v2`** | `0.7915` | `0.7016` | **`0.7627`** | `0.6227` | `0.7438` |
| **5** | **`sortify_yolo11s_calibrated_aug`** | `0.8072` | `0.6890` | **`0.7584`** | `0.6073` | `0.7434` |
| **6** | **`sortify_yolo11s_generalization_v3`** | `0.7908` | `0.6950` | **`0.7567`** | `0.6141` | `0.7398` |
| **7** | **`sortify_yolo11m_calibrated_aug`** | `0.7984` | `0.6904` | **`0.7530`** | `0.6101` | `0.7405` |

## Per-Class mAP@50 Detailed Breakdown

| Model Run | `paper_cardboard` | `plastic_bottle` | `metal` | `flexible_plastic` | `sanitary_ppe_waste` | `organic` | `battery_ewaste` | `hazardous_medical` |
| :--- | :--: | :--: | :--: | :--: | :--: | :--: | :--: | :--: |
| **`sortify_yolo11s_8cls_streamlined`** | `0.546` | `0.849` | `0.701` | `0.618` | `0.878` | `0.691` | `0.963` | `0.911` |
| **`sortify_yolo11s_10cls`** | `-` | `0.869` | `0.824` | `-` | `0.878` | `0.612` | `0.986` | `0.890` |
| **`sortify_yolo11s_8cls_real_organic`** | `0.691` | `0.889` | `0.651` | `0.614` | `0.877` | `0.548` | `0.950` | `0.896` |
| **`sortify_yolo11s_8cls_v2`** | `0.716` | `0.767` | `0.455` | `0.708` | `0.871` | `0.689` | `0.982` | `0.914` |
| **`sortify_yolo11s_calibrated_aug`** | `-` | `0.876` | `0.798` | `-` | `0.864` | `0.627` | `0.988` | `0.868` |
| **`sortify_yolo11s_generalization_v3`** | `0.616` | `0.779` | `0.655` | `0.670` | `0.835` | `0.646` | `0.984` | `0.867` |
| **`sortify_yolo11m_calibrated_aug`** | `-` | `0.866` | `0.779` | `-` | `0.847` | `0.616` | `0.979` | `0.864` |

## Hardware & Environment Notes

- **VRAM Budget:** 24GB (NVIDIA RTX 3090 / 4090 / A10G / L4 / V100-32G)
- **Precision:** Automatic Mixed Precision (`amp=True`) enabled across all single-stage and two-stage runs
- **Evaluation Split:** Held-out `Dataset/images/test` split with zero data leakage

