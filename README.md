# Mammographic Microcalcification Segmentation Benchmark (14 Models)

**Native-Resolution, Whole-Mammogram Benchmark Across 14 Published Segmentation Architectures**
*Group 11: Alex Pham, Hoang Ngo, Sai Chaithrik, Mekhala, Akshay Parvthareddy | Advisor: Dr. Jun Bai*

This repository contains the complete **14-model native-resolution microcalcification (MC) segmentation benchmark**:
- **Pinned patient-grouped 5-fold CSAW-S splits & external INbreast cohorts** (`splits/`) with zero-dependency SHA-256 & non-overlap verification (`scripts/validate_splits.py`).
- **Unified training, native Hanning-tiled whole-mammogram inference, and multi-metric evaluation code** (`benchmark/`) covering all **12 shared-protocol architectures** plus the **2 MC-specific specialist pipelines** (`DeepMiCa` and `HDoGReg`), alongside the lightweight starter CLI (`mcbench/`).
- **Target-level contour quality & physical patch-feature stratification** (`495,460` saved prediction masks across `8,506` unique targets: `1,785` CSAW-S components, `2,678` INbreast293 contours, and `4,043` INbreast293 points) in `data/` and `figures/`.
- **Full IEEE manuscript & 56-table Supplementary Material** (`manuscript/`).

---

## Quick Verification & Smoke Tests (Runs Out of the Box on CPU)

```bash
# 1. Verify pinned 5-fold patient splits AND exact SHA-256 integrity of every file in this repository:
python scripts/validate_splits.py

# 2. Validate the 12-model shared-protocol matrix & 5-fold split membership:
python benchmark/bench.py --config pyproject.example.toml validate

# 3. Run an end-to-end training + native whole-image tiling smoke test (Plain U-Net on CPU):
python benchmark/bench.py --config pyproject.example.toml smoke --model unet --device cpu --microbatch 2 --inference-batch 2

# 4. Recompute Spearman & partial correlations directly from the 495,460-mask target tables:
python benchmark/analysis/correlate_benchmark_specks.py data/speck_patterns_14models --out-dir /tmp/speck_corr_check

# 5. Run the full automated test suite (splits, forward/backward smoke, HDoG proposals, metrics, 14-model parity):
python -m pytest -q
```

---

## 14 Evaluated Models (5 Architectural Families)

1. **From-Scratch Biomedical CNN U-Nets:** `Plain U-Net`, `nnU-Net v2 2D` (`PlainConvUNet` 7-stage), `FR-UNet`
2. **Pretrained CNN Encoders (Controlled Backbone Comparison):** `EfficientNet-B5` (ImageNet), `Mammo-CLIP-B5` (Mammography Vision–Language)
3. **Hierarchical & Pure Transformers:** `Swin-T` (frozen encoder + conv decoder), `Swin-Unet` (pure transformer U-Net on native `224 × 224` tiles)
4. **General & Medical Vision Foundation Models:** `DINOv3-S/16`, `DINOv3-L/16`, `Dino U-Net-S`, `Dino U-Net-L`, `MedSAM ViT-B` (prompt-free)
5. **MC-Specific Specialist Pipelines:** `DeepMiCa` (`benchmark/specialists/train_deepmica.py`), `HDoGReg` (`benchmark/specialists/train_hdogreg.py`)

---

## Headline Results (5-Fold CSAW-S → External INbreast293)

- **CSAW-S (In-Domain, 5-fold patient-grouped):** **Dino U-Net-L** leads Mean IoU (`47.40%`), Mean Dice (`61.52%`), Pooled IoU (`44.1%`), and lowest false alarms (`2.96 FP/image`), while **Swin-T** leads locked component recall (`71.78%`).
- **INbreast293 (External Zero-Shot, 293 positive mammograms):** Compact **Dino U-Net-S** (`27.80M` params, `11.6×` smaller than Dino U-Net-L) ranks #1 in Mean IoU (`39.56%`) and Mean Dice (`49.36%`), while **Dino U-Net-L** leads Pooled IoU (`32.85%`) and lowest false alarms (`2.16 FP/image`).
- **Contour-Level Segmentation Quality (`2,678` INbreast293 contours, 5-fold mean):**
  - **FR-UNet** leads unconditional contour IoU (`47.7%`, Dice `56.2%`, `62.1%` ≥50% coverage, `45.2%` ≥75% coverage) and achieves **`62.8%` hit-conditional IoU (`74.0%` Dice)** on detected contours (`76.0%` touch rate).
  - **Dino U-Net-S** ranks #2 in unconditional contour IoU (`43.2%`, Dice `52.0%`, **`57.5%` hit-conditional IoU / `69.2%` Dice**) while keeping false alarms `3.4×` lower than FR-UNet (`2.45` vs. `8.28 FP/image`).
  - **MedSAM ViT-B** leads raw contour contact (`78.3%`, `42.5%` IoU), and **nnU-Net v2 2D** leads exact `1 × 1` point touch (`23.7%` across `4,043` points) alongside `58.9%` hit-conditional contour IoU (`70.7%` Dice).
  - Across all 14 models, **local contrast (CNR; ρ = +0.67)** and **multi-scale DoG prominence (ρ = +0.60)** drive contour accuracy, whereas **nearby bright distractors (ρ = −0.54)** and **1–4 px specks (`8.8%–13.3%` IoU)** remain the primary failure modes.

---

## Visual Highlights

### Stratified Contour Segmentation Heatmap (INbreast293 — 14 Models)
![INbreast293 Contour Heatmap](figures/heatmaps/heatmap-contour.png)

### Patch Physical Feature Correlations Across 14 Models
![Correlation Heatmap](figures/heatmaps/correlation-heatmap.png)

### Whole-Image FROC Curves (CSAW-S & INbreast293)
| CSAW-S (5-Fold Validation) | INbreast293 (External Zero-Shot) |
|---|---|
| ![CSAW-S FROC](figures/froc/fig1-csaw-froc-14models.png) | ![INbreast293 FROC](figures/froc/fig2-inbreast-froc-14models.png) |

---

## Repository Layout

```text
mcseg-bench/
├── README.md
├── pyproject.example.toml                       # Unified config for all 12 shared-protocol models
├── checksums.sha256                             # Exact SHA-256 manifest verified by scripts/validate_splits.py
├── splits/                                      # Pinned 5-fold CSAW-S & INbreast cohort definitions
├── scripts/
│   └── validate_splits.py                       # Standard-library split & repository checksum validator
├── benchmark/                                   # Full 14-model benchmark implementation
│   ├── bench.py                                 # CLI: validate | smoke | train | evaluate | report
│   ├── models.py                                # Model builder for all 12 shared-protocol architectures
│   ├── official_adapters.py                     # Adapters for official FR-UNet & Swin-Unet repos
│   ├── dino_compatibility.py                    # Contiguous attention backward helper for Dino U-Net
│   ├── data.py                                  # 16-bit preprocessing, PatchDataset, Hanning tiling, tissue mask
│   ├── metrics.py & metrics_report.py           # Pixel, component, coverage, point/contour & bootstrap metrics
│   ├── specialists/                             # Retraining pipelines for DeepMiCa & HDoGReg + HDoG detector
│   └── analysis/                                # Target-level speck-pattern & Spearman correlation scripts
├── mcbench/                                     # Lightweight standalone starter CLI (`python -m mcbench demo`)
├── tests/                                       # Pytest suite (`test_protocol.py` + `test_benchmark_14models.py`)
├── manuscript/                                  # Main IEEE Word report + 56-table Supplementary Material
├── figures/                                     # FROC curves, 14-model heatmaps, atlases, and summary tables
└── data/                                        # 14-model contour summary & 495,460-mask speck-pattern tables
```

---

## Data Licensing & Privacy

Source mammograms from **CSAW-S** and **INbreast** must be obtained from their respective dataset providers under their data-use agreements and are **not redistributed** in this repository. All target-level evaluation tables use anonymized identifiers with zero protected health information (PHI).

---

## Additional Documentation & Dataset Preparation Guides

- [CSAW-S Raw NumPy & Calcification-Only Mask Preparation](docs/CSAW_S_PREPARATION.md) (`scripts/csaw_s/`)
- [Registered Patient Split Definitions](splits/README.md)
- [Evaluation Protocol & Reference Limitations](docs/PROTOCOL.md)
- [Student Quickstart & Baseline Settings](docs/STUDENT_QUICKSTART.md) | [Baseline Settings](docs/BASELINE_SETTINGS.md)
- [DINOv3 & Dino U-Net Notes](docs/DINOV3_MODELS.md) | [EfficientNet-B5 & Mammo-CLIP Notes](docs/EFFICIENTNET_B5.md)
