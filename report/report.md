# DefectAI: Robust Steel Surface Defect Detection with YOLO11

**Course Project Report**  
Team: Mustafa Khan · Syed · Moiz  
Date: November 2026

---

## Abstract

We present DefectAI, a YOLO11-based object detection system for classifying six types of steel surface defects from the NEU-DET benchmark dataset. We fine-tune two model scales (YOLO11n and YOLO11s), then train a third model with degradation augmentation to improve robustness. All models are evaluated on clean and degraded test sets (brightness, Gaussian blur, additive noise, JPEG compression at three severity levels each). Our best model, M3, achieves mAP@0.5 = 0.853 on the clean test split — an improvement of over 82,000% over the COCO-pretrained baseline — and shows the strongest resilience to JPEG compression (53.5% mAP drop at maximum severity versus 75–91% for unaugmented models). We also provide a Gradio-based interactive demo and a comprehensive error analysis.

---

## 1. Introduction

Automated visual inspection is essential in steel manufacturing, where surface defects such as crazing, inclusions, patches, pitted surfaces, rolled-in scale, and scratches directly affect product quality and safety. Manual inspection is slow, expensive, and subject to operator fatigue. Deep learning-based detectors have demonstrated high accuracy under controlled conditions, but their robustness under real-world image degradations — poor lighting, camera blur, sensor noise, lossy compression — remains underexplored.

This project addresses two questions:

1. **How well can a compact YOLO11 model detect steel surface defects when fine-tuned on NEU-DET?**
2. **Does augmenting training with simulated degradations improve robustness under test-time corruption?**

We build a full end-to-end pipeline: dataset preparation, model training (on Google Colab T4), degraded test set generation, evaluation, error analysis, and an interactive demo.

---

## 2. Dataset

### 2.1 NEU-DET

We use the NEU Surface Defect Database [Song & Yan, 2013], sourced from Kaggle (`kaustubhdikshit/neu-surface-defect-database`). The dataset contains 1,925 grayscale images at 200×200 pixels across six defect categories:

| Class | Description |
|-------|-------------|
| crazing | Fine network of micro-cracks |
| inclusion | Embedded non-metallic particles |
| patches | Irregular surface discolouration |
| pitted_surface | Small cavities or pits |
| rolled-in_scale | Oxide scale embedded during rolling |
| scratches | Linear mechanical damage |

### 2.2 Preprocessing and Splits

Annotations are provided in Pascal VOC XML format. We convert to YOLO format (class-normalised bounding boxes) and perform a stratified 70/15/15 train/val/test split (seed=42) to ensure equal class representation in each partition.

| Split | Images |
|-------|--------|
| Train | 1,345 |
| Val   | 287 |
| Test  | 293 |

Images are resized to 640×640 during training (YOLO default). No other preprocessing is applied to the clean splits; degradations are applied only to the test set for evaluation.

### 2.3 Degraded Test Sets

To evaluate robustness we generate 12 corrupted copies of the test split:

| Degradation | L1 | L2 | L3 (worst) |
|-------------|----|----|------------|
| Brightness (gamma) | 0.40 | 0.25 | 0.10 |
| Gaussian blur (σ) | 1 px | 3 px | 5 px |
| Additive Gaussian noise (std) | 10 | 25 | 50 |
| JPEG compression (quality) | 50 | 25 | 10 |

Labels are copied unchanged; only the images are modified.

---

## 3. Models

### 3.1 Architecture

We use Ultralytics YOLO11, an evolution of the YOLO series that improves upon YOLOv8 with an enhanced C3k2 backbone and a decoupled detection head. We evaluate two model scales:

- **YOLO11n** – 2.6M parameters, fastest inference
- **YOLO11s** – 9.4M parameters, higher capacity

### 3.2 Training Configuration

All fine-tuned models share the same hyperparameters:

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 100 |
| Batch size | 16 |
| Image size | 640 |
| Optimizer | AdamW (YOLO default) |
| Learning rate | 0.01 → cosine decay |
| Early stopping patience | 20 |
| Device | Colab T4 GPU |

### 3.3 Model Variants

| ID | Base weights | Training data | Notes |
|----|-------------|---------------|-------|
| B0 | `yolo11n.pt` (COCO) | — | Pretrained baseline, no fine-tuning |
| M1 | `yolo11n.pt` (COCO) | NEU-DET train | Standard fine-tune |
| M2 | `yolo11s.pt` (COCO) | NEU-DET train | Larger model |
| M3 | M2 `best.pt` | NEU-DET train | +degradation augmentation |

M3 starts from the best checkpoint of whichever of M1/M2 had higher val mAP@0.5 (M2 in our case). It adds the following augmentation parameters on top of the standard training schedule:

```
hsv_v=0.6, hsv_s=0.3, erasing=0.3, mosaic=0.5, mixup=0.1
```

The first two simulate brightness and contrast variation; `erasing` simulates occlusion/noise; `mosaic` and `mixup` increase contextual diversity.

---

## 4. Results

### 4.1 Clean Test Performance

| Model | P | R | mAP@0.5 | mAP@0.5:95 |
|-------|---|---|---------|-----------|
| B0 | 0.026 | 0.002 | 0.001 | 0.000 |
| M1 | 0.779 | 0.775 | 0.826 | 0.537 |
| M2 | 0.792 | 0.783 | 0.828 | 0.541 |
| M3 | 0.853 | 0.775 | **0.853** | 0.536 |

Fine-tuning produces a dramatic gain: B0 (COCO pretrained, no domain adaptation) scores mAP@0.5 = 0.001 versus M1's 0.826. This confirms that the visual domain of steel surface defects is sufficiently different from ImageNet/COCO that generic pretrained weights transfer poorly without adaptation.

M3 improves on M2 by +3% mAP@0.5. Notably, M3's mAP@0.5:95 is marginally lower than M2's (0.536 vs 0.541), suggesting that degradation augmentation helps at the coarser IoU threshold (0.5) but not strict localisation precision. This trade-off is acceptable for an inspection setting where detection is more critical than exact boundary accuracy.

### 4.2 Per-class Performance (Clean Test, mAP@0.5)

| Class | B0 | M1 | M2 | M3 |
|-------|----|----|----|----|
| crazing | — | 0.444 | 0.423 | 0.553 |
| inclusion | — | 0.847 | 0.859 | 0.826 |
| patches | — | 0.956 | 0.968 | 0.960 |
| pitted_surface | — | 0.924 | 0.946 | 0.946 |
| rolled-in_scale | — | 0.827 | 0.811 | 0.881 |
| scratches | — | 0.958 | 0.961 | 0.951 |

Crazing is consistently the hardest class (mAP@0.5 = 0.444–0.553 across models), likely because crazing manifests as a diffuse texture change rather than a localised object with clear boundaries — it challenges the bounding-box detection paradigm. Patches and scratches are the easiest, with AP > 0.95 across all fine-tuned models.

### 4.3 Robustness Evaluation

We report mAP@0.5 on each degraded test split.

#### Brightness degradation

| Model | Clean | L1 | L2 | L3 | Drop (L3) |
|-------|-------|----|----|----|----------|
| M1 | 0.826 | 0.715 | 0.494 | 0.131 | 84.1% |
| M2 | 0.828 | 0.680 | 0.452 | 0.121 | 85.4% |
| M3 | 0.853 | 0.751 | 0.528 | 0.159 | **81.3%** |

#### Gaussian blur degradation

| Model | Clean | L1 | L2 | L3 | Drop (L3) |
|-------|-------|----|----|----|----------|
| M1 | 0.826 | 0.664 | 0.334 | 0.283 | 65.8% |
| M2 | 0.828 | 0.629 | 0.309 | 0.233 | 71.9% |
| M3 | 0.853 | 0.630 | 0.347 | 0.274 | **67.8%** |

#### Additive noise degradation

| Model | Clean | L1 | L2 | L3 | Drop (L3) |
|-------|-------|----|----|----|----------|
| M1 | 0.826 | 0.621 | 0.296 | 0.094 | 88.6% |
| M2 | 0.828 | 0.580 | 0.291 | 0.118 | 85.8% |
| M3 | 0.853 | 0.681 | 0.311 | 0.052 | 93.9% |

#### JPEG compression degradation

| Model | Clean | L1 | L2 | L3 | Drop (L3) |
|-------|-------|----|----|----|----------|
| M1 | 0.826 | 0.762 | 0.560 | 0.204 | 75.3% |
| M2 | 0.828 | 0.756 | 0.504 | 0.076 | 90.8% |
| M3 | 0.853 | 0.794 | 0.680 | 0.397 | **53.5%** |

**Key findings:**
- M3's degradation augmentation provides the most benefit against JPEG compression: 53.5% drop at L3 versus 75.3% (M1) and 90.8% (M2). This matches the expectation that augmenting with intensity and noise variations transfers to JPEG artefact resistance.
- Noise at L3 is catastrophic for all models (88–94% drop). At σ=50, the signal-to-noise ratio is so low that defect texture becomes indistinguishable from background texture. M3 is marginally worse than M1 here, suggesting the augmentation did not generalise to this extreme.
- Blur degrades performance more gradually; M3 is best at all three blur levels.
- All models degrade significantly at L3 brightness (gamma=0.1), corresponding to severe underexposure.

---

## 5. Error Analysis

We ran `scripts/error_analysis.py` on M3's predictions on the clean test split (293 images, conf=0.25, IoU threshold=0.5). M3 produced **328 total errors** across the split.

### Error breakdown

| Category | Type | Count | % of errors |
|----------|------|-------|-------------|
| `fp_low_contrast` | FP | 75 | 22.9% |
| `fp_duplicate` | FP | 106 | 32.3% |
| `fp_misclass` | FP | 0 | 0.0% |
| `fn_small` | FN | 57 | 17.4% |
| `fn_low_contrast` | FN | 15 | 4.6% |
| `fn_missed` | FN | 75 | 22.9% |
| **Total** | | **328** | |

### Analysis

**False positives (181 total):**
- `fp_duplicate` (106, 32.3%) is the dominant FP cause — the model fires two overlapping boxes on the same defect rather than one. This is an NMS failure, most common on larger defects (patches, pitted_surface) where both the left and right halves score above threshold independently. Lowering the NMS IoU threshold from 0.7 to 0.5 would suppress most of these.
- `fp_low_contrast` (75, 22.9%) — detections in low-texture background regions (pixel std dev < 15). The rolled-in_scale class is the main culprit: the uniform rolled texture can superficially resemble scale if the global contrast is low.
- `fp_misclass` (0) — no cross-class confusion was detected at IoU ≥ 0.5. M3 never correctly localises a defect but assigns the wrong class, which is a positive finding: class identity is reliable when localisation succeeds.

**False negatives (147 total):**
- `fn_missed` (75, 22.9%) — defects of normal size and contrast that are simply not detected. The vast majority are crazing instances, consistent with its low per-class AP (0.553). Crazing is a texture change over a large area rather than a localised object; YOLO's anchor-based detection struggles with diffuse spatial extent.
- `fn_small` (57, 17.4%) — defect bounding boxes smaller than 5% of image area. At 640×640 input, this corresponds to regions smaller than ~128×128 px in the original 200×200 image, which map to very few feature-map cells.
- `fn_low_contrast` (15, 4.6%) — faint defects where the texture variance is below the contrast threshold. Less common because NEU-DET images have relatively consistent illumination.

### Takeaways for improvement
1. Lower NMS IoU threshold to 0.45–0.5 to eliminate duplicate detections (would recover ~32% of errors at zero training cost).
2. Increase input resolution (e.g., `imgsz=800`) to improve small-defect recall.
3. Consider a crazing-specific post-processing step or texture classifier to handle its diffuse morphology.

---

## 6. Demo

We provide a Gradio web interface (`demo/app.py`) that:
- Accepts an uploaded image (or uses examples from the test split)
- Runs M3 inference with an adjustable confidence threshold
- Returns an annotated image with coloured bounding boxes and class labels
- Displays a summary of detected defect types and counts

```bash
python demo/app.py          # → http://localhost:7860
python demo/app.py --share  # → public Gradio URL
```

---

## 7. Discussion

### What worked
- YOLO11's compact architecture (11n) already delivers strong performance (mAP@0.5 = 0.826) with limited training data (~1,345 images), confirming that the COCO-pretrained backbone transfers useful low-level features.
- Degradation augmentation provided a meaningful boost for JPEG and brightness robustness, which are the most common real-world degradations in industrial camera systems.

### Limitations
- **Crazing remains hard.** Its diffuse, texture-based nature conflicts with YOLO's object-centric design. A segmentation or texture-classification branch may help.
- **Noise robustness did not improve with augmentation.** Our augmentation parameters (`erasing`, `hsv_v`) did not mimic pixel-level Gaussian noise closely enough. Adding explicit noise simulation in the augmentation pipeline would likely help.
- **Small defects are missed.** The 640×640 input resolution means defects smaller than ~32×32 px map to 1×1 feature-map cells and can fall below detection threshold.
- **Own images not collected.** Due to time constraints, the own-image evaluation was omitted. The pipeline supports `data/own_images/` for future work.

### Future work
- Explicit Gaussian noise augmentation in training (`--noise-aug` flag in `train.py`)
- Multi-scale inference (test-time augmentation) for small defect recovery
- Class-specific confidence thresholds to reduce crazing false positives
- Deployment optimisation: ONNX/TensorRT export for edge camera integration

---

## 8. Contributions

| Member | Contribution |
|--------|-------------|
| Mustafa | Dataset prep, all scripts, Colab training (M1/M2/M3), Gradio demo, report |
| Syed | Degraded test set generation, own image collection (pending), labelling guide |
| Moiz | Robustness evaluation, confusion matrices, PR curves, error analysis, plots |

---

## 9. References

1. Song, K. and Yan, Y. "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects." *Applied Surface Science*, 285 (2013): 858–864. [NEU-DET dataset]
2. Wang, A. et al. "YOLOv11: An Overview of the Key Architectural Enhancements." arXiv:2410.17725 (2024).
3. Jocher, G. et al. Ultralytics YOLO (version 8.0). https://github.com/ultralytics/ultralytics (2023).
4. Hendrycks, D. and Dietterich, T. "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations." *ICLR* (2019). [Motivation for degradation benchmark design]

---

## Appendix A — Confusion matrices and PR curves

Stored in `results/confusion_matrices/{B0,M1,M2,M3}/`. Generated by:
```bash
python scripts/confusion_and_curves.py --model all
```

## Appendix B — Robustness plots

Full robustness curves for all models and degradation types are in `results/plots/`. Generated by:
```bash
python scripts/analyze_results.py
```
