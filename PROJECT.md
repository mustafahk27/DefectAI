# DefectAI – Project Tracker

**Course deadline:** Week 16 presentation  
**Team:** Mustafa (training + demo) · Syed (data + annotation) · Moiz (evaluation + analysis)

---

## Status at a glance

| Stage | Owner | Status |
|-------|-------|--------|
| Dataset prep (NEU-DET → YOLO) | Mustafa | ✅ Done |
| B0 baseline evaluation | Mustafa | ✅ Done |
| M1 training (YOLO11n) | Mustafa | ✅ Done |
| M2 training (YOLO11s) | Mustafa | ✅ Done |
| M3 training (best + aug) | Mustafa | ✅ Done |
| Degraded test sets (4×3 splits) | Syed | ✅ Done |
| Robustness evaluation (all models) | Moiz | ✅ Done |
| Confusion matrices + PR curves | Moiz | ✅ Done |
| Own image collection (~150 photos) | Syed + all | ⬜ Pending |
| Own image annotation + cross-check | Syed | ⬜ Pending |
| Error tagging (script ready) | Moiz | 🔄 Ready to run |
| Gradio demo | Mustafa | ⬜ Pending |
| Report draft | All | ⬜ Pending |
| Final submission + presentation | All | ⬜ Pending |

---

## Week-by-week milestones

### Week 10 ✅ / 🔄
- [x] Project scaffold (scripts, folder structure, README)
- [x] NEU-DET downloaded and converted to YOLO format
  - Train: 1345 · Val: 287 · Test: 293 images
  - Classes: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches
- [x] Project venv set up (`.venv`, Python 3.11, all deps installed)
- [ ] B0 baseline evaluated on clean test split
- [ ] M1 (YOLO11n) trained on Colab

### Week 11
- [ ] M1 evaluated on clean test
- [ ] M2 (YOLO11s) trained on Colab
- [ ] M2 evaluated, compare vs M1

### Week 11–12
- [ ] Own images photographed (Syed + all members)
  - Target: ~50 images each for scratches, pitted_surface, patches
  - Setup: phone, plain background, two lighting setups, grayscale+crop
- [ ] Labelling guide written (Syed)
- [ ] Own images labelled in CVAT/Label Studio
- [ ] 20% cross-check IoU computed and recorded

### Week 12
- [ ] Degraded test sets generated (`python scripts/generate_degradations.py`)
  - 4 types × 3 levels = 12 test variants
- [ ] M2 evaluated on degraded sets

### Week 13
- [ ] M3 identified (best of M1/M2 by val mAP50)
- [ ] M3 trained with degradation augmentation
- [ ] Full robustness runs on all models (M1, M2, M3, B0)
- [ ] Robustness plots generated

### Week 14
- [ ] Error tagging: FP/FN categorised by cause
- [ ] Per-class analysis written up
- [ ] Confusion matrices + PR curves finalised

### Week 15
- [ ] Gradio demo working end-to-end
- [ ] Report draft complete (8–10 pages)
- [ ] README + run instructions verified by a second member
- [ ] Clean notebook for submission

### Week 16
- [ ] Final submission
- [ ] 10-min presentation + demo
- [ ] Individual oral defense

---

## Dataset

| Split | Images | Location |
|-------|--------|----------|
| Train | 1345 | `data/processed/images/train/` |
| Val   | 287  | `data/processed/images/val/` |
| Test  | 293  | `data/processed/images/test/` |

YAML: `data/processed/dataset.yaml`

Own images go in: `data/own_images/images/` and `data/own_images/labels/`

---

## Models

| ID | Weights path | P | R | Test mAP50 | Test mAP50:95 | Notes |
|----|-------------|---|---|------------|--------------|-------|
| B0 | `yolo11n.pt` (COCO) | 0.026 | 0.002 | 0.001 | 0.000 | No fine-tuning — near-zero as expected |
| M1 | `models/M1/weights/best.pt` | 0.779 | 0.775 | 0.826 | 0.537 | YOLO11n |
| M2 | `models/M2/weights/best.pt` | 0.792 | 0.783 | 0.828 | 0.541 | YOLO11s |
| M3 | `models/M3/weights/best.pt` | 0.853 | 0.775 | **0.853** | 0.536 | Best of M1/M2 + degradation aug |

Fine-tuning gain: B0 → M1  mAP50 0.001 → 0.826 (+82,500%)

---

## Key results (fill in)

### Clean test mAP50 by model

| Model | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches | overall |
|-------|---------|-----------|---------|----------------|-----------------|-----------|---------|
| B0    | — | — | — | — | — | — | 0.001 |
| M1    | 0.444 | 0.847 | 0.956 | 0.924 | 0.827 | 0.958 | 0.826 |
| M2    | 0.423 | 0.859 | 0.968 | 0.946 | 0.811 | 0.961 | 0.828 |
| M3    | 0.553 | 0.826 | 0.960 | 0.946 | 0.881 | 0.951 | 0.853 |

*(M2/M3 degraded-split robustness rows: fill in after evaluate.py --model M2/M3 finishes)*

### Robustness: mAP50 across degradation levels

| Model | Degradation | Clean | L1 | L2 | L3 | Drop at L3 |
|-------|-------------|-------|----|----|----|-----------|
| M1 | brightness | 0.826 | 0.715 | 0.494 | 0.131 | **84.1%** |
| M1 | blur        | 0.826 | 0.664 | 0.334 | 0.283 | **65.8%** |
| M1 | noise       | 0.826 | 0.621 | 0.296 | 0.094 | **88.6%** |
| M1 | jpeg        | 0.826 | 0.762 | 0.560 | 0.204 | **75.3%** |
| M2 | brightness | 0.828 | 0.680 | 0.452 | 0.121 | **85.4%** |
| M2 | blur        | 0.828 | 0.629 | 0.309 | 0.233 | **71.9%** |
| M2 | noise       | 0.828 | 0.580 | 0.291 | 0.118 | **85.8%** |
| M2 | jpeg        | 0.828 | 0.756 | 0.504 | 0.076 | **90.8%** |
| M3 | brightness | 0.853 | 0.751 | 0.528 | 0.159 | **81.3%** |
| M3 | blur        | 0.853 | 0.630 | 0.347 | 0.274 | **67.8%** |
| M3 | noise       | 0.853 | 0.681 | 0.311 | 0.052 | **93.9%** |
| M3 | jpeg        | 0.853 | 0.794 | 0.680 | 0.397 | **53.5%** |

M3 (degradation-augmented) shows strongest JPEG resilience (53.5% drop vs 75–91% for M1/M2). All models remain highly sensitive to noise at L3.

---

## How to run (quick reference)

```bash
# Activate venv
source .venv/bin/activate

# 1. Dataset already prepared. Re-run if needed:
python scripts/prepare_dataset.py

# 2. Train (run on Colab — see notebooks/DefectAI_Training.ipynb)
python scripts/train.py --model M1
python scripts/train.py --model M2
python scripts/train.py --model M3   # after M1 and M2 are done

# 3. Generate degraded test sets
python scripts/generate_degradations.py

# 4. Evaluate everything
python scripts/evaluate.py --model all

# 5. Confusion matrices + PR curves
python scripts/confusion_and_curves.py --model all

# 6. Demo
python demo/app.py
```

---

## AI use log

| Date | Tool | Used for |
|------|------|----------|
| 2026-11-28 | Claude Code | Project scaffold, all scripts, Colab notebook, PROJECT.md |
| 2026-11-29 | Claude Code | error_analysis.py, robustness plots, PROJECT.md updates |

All generated code reviewed and tested by team.

---

## Notes / decisions

- NEU-DET Kaggle version (`kaustubhdikshit/neu-surface-defect-database`) has 1925 images (slightly more than the original 1800). All 6 classes present and balanced enough.
- Labelling guide for own images: map rust patches → `patches`, corrosion pits → `pitted_surface`, linear damage → `scratches`. Crazing/inclusion/rolled-in_scale not expected in own photos — state this explicitly in report.
- M3 starting weights = best.pt from whichever of M1/M2 has higher val mAP50.
