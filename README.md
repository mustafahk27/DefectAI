# DefectAI – Industrial Surface Defect Detection

Fine-tuned YOLO11 for detecting six types of steel surface defects from the NEU-DET dataset,
with a robustness evaluation across brightness, blur, noise and JPEG degradations.

## Project structure

```
DefectAI/
├── data/
│   ├── raw/NEU-DET/          ← place downloaded NEU-DET here
│   ├── processed/             ← YOLO-format dataset (auto-generated)
│   ├── degraded/              ← degraded test sets (auto-generated)
│   └── own_images/            ← our own photos (images/ and labels/)
├── models/                    ← training outputs (B0/M1/M2/M3)
├── results/
│   ├── metrics/               ← CSV files per model
│   ├── plots/                 ← robustness curves
│   └── confusion_matrices/    ← confusion matrix + PR curve images
├── scripts/
│   ├── prepare_dataset.py     ← NEU-DET → YOLO format + 70/15/15 split
│   ├── train.py               ← train B0 / M1 / M2 / M3
│   ├── generate_degradations.py ← create degraded test copies
│   ├── evaluate.py            ← run all evaluations, save CSVs
│   └── confusion_and_curves.py  ← confusion matrices + PR curves
├── demo/
│   └── app.py                 ← Gradio demo
├── notebooks/                 ← exploratory / report notebooks
└── requirements.txt
```

## Classes

| Index | Name | Description |
|-------|------|-------------|
| 0 | crazing | Fine network of surface cracks |
| 1 | inclusion | Embedded foreign material |
| 2 | patches | Irregular patches of different texture |
| 3 | pitted_surface | Small pits or cavities |
| 4 | rolled-in_scale | Scale pressed in during rolling |
| 5 | scratches | Linear surface damage |

## Setup

```bash
pip install -r requirements.txt
```

## Step-by-step run

### 1. Prepare dataset
Download NEU-DET and place it at `data/raw/NEU-DET/` (needs `IMAGES/` and `ANNOTATIONS/` subdirs).
```bash
python scripts/prepare_dataset.py --src data/raw/NEU-DET --dst data/processed
```

### 2. Train models

**B0** – pretrained baseline (no training needed, just evaluate):
```bash
python scripts/evaluate.py --model B0 --split test
```

**M1** – YOLO11n fine-tuned:
```bash
python scripts/train.py --model M1
```

**M2** – YOLO11s fine-tuned:
```bash
python scripts/train.py --model M2
```

**M3** – best of M1/M2 retrained with degradation augmentation:
```bash
python scripts/train.py --model M3
```

Or train everything in sequence:
```bash
python scripts/train.py --model all
```

### 3. Generate degraded test sets
```bash
python scripts/generate_degradations.py
```

### 4. Evaluate all models
```bash
python scripts/evaluate.py --model all
```
Outputs CSVs to `results/metrics/` and robustness plots to `results/plots/`.

### 5. Confusion matrices and PR curves
```bash
python scripts/confusion_and_curves.py --model all
```

### 6. Run the demo
```bash
python demo/app.py
```
Opens at http://localhost:7860

## Models

| ID | Weights | Purpose |
|----|---------|---------|
| B0 | `yolo11n.pt` (COCO) | Pretrained baseline — shows gain from fine-tuning |
| M1 | `models/M1/weights/best.pt` | YOLO11n fine-tuned |
| M2 | `models/M2/weights/best.pt` | YOLO11s fine-tuned |
| M3 | `models/M3/weights/best.pt` | Best of M1/M2 + degradation augmentation |

## Degradation test sets

Each degradation type has 3 severity levels:

| Type | L1 | L2 | L3 |
|------|----|----|-----|
| brightness (gamma) | 0.4 | 0.25 | 0.1 |
| blur (Gaussian σ) | 1 | 3 | 5 |
| noise (std dev) | 10 | 25 | 50 |
| jpeg (quality) | 50 | 25 | 10 |

## Colab

Training is designed for Google Colab T4. Set `device=0` in `train.py` (already set).
To run on CPU, change `device=0` to `device='cpu'` in `scripts/train.py`.

## AI use log

| Tool | Used for |
|------|----------|
| Claude Code | Initial scaffold, script templates, debugging |

All generated code has been tested and reviewed by the team.

## References

- Song, K. and Yan, Y. NEU surface defect database, Northeastern University. IEEE DataPort DOI: 10.21227/j84r-f770
- Ultralytics YOLO11 documentation: https://docs.ultralytics.com
