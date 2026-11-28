# DefectAI – Project Tracker

**Course deadline:** Week 16 presentation  
**Team:** Mustafa (training + demo) · Syed (data + annotation) · Moiz (evaluation + analysis)

---

## Status at a glance

| Stage | Owner | Status |
|-------|-------|--------|
| Dataset prep (NEU-DET → YOLO) | Mustafa | ✅ Done |
| B0 baseline evaluation | Mustafa | ⬜ Pending |
| M1 training (YOLO11n) | Mustafa | ⬜ Pending |
| M2 training (YOLO11s) | Mustafa | ⬜ Pending |
| Own image collection (~150 photos) | Syed + all | ⬜ Pending |
| Own image annotation + cross-check | Syed | ⬜ Pending |
| Degraded test sets (4×3 splits) | Syed | ⬜ Pending |
| M3 training (best + aug) | Mustafa | ⬜ Pending |
| Robustness evaluation (all models) | Moiz | ⬜ Pending |
| Confusion matrices + PR curves | Moiz | ⬜ Pending |
| Error tagging | Moiz | ⬜ Pending |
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

| ID | Weights path | Val mAP50 | Test mAP50 | Notes |
|----|-------------|-----------|------------|-------|
| B0 | `yolo11n.pt` (COCO) | — | — | Baseline, no fine-tuning |
| M1 | `models/M1/weights/best.pt` | | | YOLO11n |
| M2 | `models/M2/weights/best.pt` | | | YOLO11s |
| M3 | `models/M3/weights/best.pt` | | | Best of M1/M2 + degradation aug |

*(Fill in mAP50 values as training completes)*

---

## Key results (fill in)

### Clean test mAP50 by model

| Model | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches | overall |
|-------|---------|-----------|---------|----------------|-----------------|-----------|---------|
| B0    | | | | | | | |
| M1    | | | | | | | |
| M2    | | | | | | | |
| M3    | | | | | | | |

### Robustness drop (mAP50 at L3 severity vs clean)

| Model | brightness | blur | noise | jpeg |
|-------|-----------|------|-------|------|
| M1    | | | | |
| M2    | | | | |
| M3    | | | | |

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

All generated code reviewed and tested by team.

---

## Notes / decisions

- NEU-DET Kaggle version (`kaustubhdikshit/neu-surface-defect-database`) has 1925 images (slightly more than the original 1800). All 6 classes present and balanced enough.
- Labelling guide for own images: map rust patches → `patches`, corrosion pits → `pitted_surface`, linear damage → `scratches`. Crazing/inclusion/rolled-in_scale not expected in own photos — state this explicitly in report.
- M3 starting weights = best.pt from whichever of M1/M2 has higher val mAP50.
