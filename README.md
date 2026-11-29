# DefectAI – Industrial Surface Defect Detection

Fine-tuned YOLO11 for detecting six types of steel surface defects from the NEU-DET dataset,
with a robustness evaluation across four image degradation types at three severity levels.

**Team:** Mustafa (training + demo) · Syed (data + annotation) · Moiz (evaluation + analysis)

---

## Quick start (inference only)

```bash
git clone <repo>
cd DefectAI
pip install -r requirements.txt
python demo/app.py
```

Opens at **http://localhost:7860** — upload any steel surface image and hit "Detect Defects".

Weights are not tracked in git (too large). Download from Google Drive or re-train using the Colab notebook (see below).

---

## Project structure

```
DefectAI/
├── data/
│   ├── raw/NEU-DET/            ← place downloaded NEU-DET here (not tracked)
│   ├── processed/              ← YOLO-format dataset (auto-generated, not tracked)
│   ├── degraded/               ← degraded test sets (auto-generated, not tracked)
│   └── own_images/             ← our own photos (not tracked)
├── models/                     ← training outputs – not tracked (download from Drive)
│   ├── M1/weights/best.pt
│   ├── M2/weights/best.pt
│   └── M3/weights/best.pt
├── results/
│   ├── metrics/                ← CSV files per model (tracked)
│   ├── plots/                  ← robustness curves + comparison charts (tracked)
│   └── confusion_matrices/     ← confusion matrix + PR curve images (tracked)
├── scripts/
│   ├── prepare_dataset.py      ← NEU-DET XML → YOLO .txt + stratified split
│   ├── train.py                ← train B0 / M1 / M2 / M3
│   ├── generate_degradations.py← create degraded test copies
│   ├── evaluate.py             ← run all evaluations, save CSVs
│   ├── confusion_and_curves.py ← confusion matrices + PR curves
│   ├── analyze_results.py      ← generate all plots from CSVs
│   └── error_analysis.py       ← FP/FN tagging with cause categories
├── demo/
│   └── app.py                  ← Gradio demo
├── notebooks/
│   └── DefectAI_Training.ipynb ← Colab training notebook
├── PROJECT.md                  ← living status tracker
└── requirements.txt
```

---

## Classes

| Index | Name | Description |
|-------|------|-------------|
| 0 | crazing | Fine network of surface cracks |
| 1 | inclusion | Embedded foreign material |
| 2 | patches | Irregular patches of different texture |
| 3 | pitted_surface | Small pits or cavities |
| 4 | rolled-in_scale | Scale pressed in during rolling |
| 5 | scratches | Linear surface damage |

---

## Setup

### Option A – Python venv (recommended for local work)

```bash
# Requires Python 3.11. If you use Homebrew Python (externally managed), use uv:
pip install uv
uv venv .venv --python 3.11
source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

### Option B – Standard pip

```bash
pip install -r requirements.txt
```

---

## Full pipeline (from scratch)

### 1. Download dataset

Place NEU-DET at `data/raw/NEU-DET/` with `IMAGES/` and `ANNOTATIONS/` subdirs.  
Kaggle source: `kaustubhdikshit/neu-surface-defect-database`

```bash
python scripts/download_dataset.py   # requires KAGGLE_API_TOKEN env var
```

### 2. Prepare dataset

```bash
python scripts/prepare_dataset.py
```

Outputs: `data/processed/images/{train,val,test}/` and matching `labels/`, plus `data/processed/dataset.yaml`.  
Split: **70 / 15 / 15** (1345 / 287 / 293 images), stratified by class, seed=42.

### 3. Train models

Training requires a GPU. Use the Colab notebook (`notebooks/DefectAI_Training.ipynb`) with a T4 runtime.

```bash
# Local (GPU required, or change device='cpu' in train.py)
python scripts/train.py --model M1   # YOLO11n, 100 epochs
python scripts/train.py --model M2   # YOLO11s, 100 epochs
python scripts/train.py --model M3   # auto-selects best of M1/M2 + degradation aug
```

### 4. Generate degraded test sets

```bash
python scripts/generate_degradations.py
```

Creates 12 test variants: 4 degradation types × 3 severity levels in `data/degraded/`.

### 5. Evaluate

```bash
python scripts/evaluate.py --model all    # saves CSVs to results/metrics/
python scripts/confusion_and_curves.py --model all
python scripts/analyze_results.py         # generates plots in results/plots/
```

### 6. Error analysis (Moiz)

```bash
python scripts/error_analysis.py --model M3
# Output: results/error_analysis/M3/error_log.csv + example crops
```

### 7. Run the demo

```bash
python demo/app.py
# Opens at http://localhost:7860
```

---

## Results summary

| Model | Architecture | mAP@0.5 | mAP@0.5:95 | Notes |
|-------|-------------|---------|-----------|-------|
| B0 | YOLO11n (COCO only) | 0.001 | 0.000 | Pretrained baseline |
| M1 | YOLO11n fine-tuned | 0.826 | 0.537 | |
| M2 | YOLO11s fine-tuned | 0.828 | 0.541 | |
| M3 | YOLO11s + deg. aug. | **0.853** | 0.536 | Best overall |

Fine-tuning gain: **+82,500%** mAP50 (B0 → M1).

### Robustness at L3 (worst severity)

| Degradation | M1 drop | M2 drop | M3 drop |
|-------------|---------|---------|---------|
| brightness  | 84.1% | 85.4% | **81.3%** |
| blur        | 65.8% | 71.9% | **67.8%** |
| noise       | 88.6% | 85.8% | 93.9% |
| jpeg        | 75.3% | 90.8% | **53.5%** |

M3's degradation augmentation significantly improved JPEG resilience (53.5% drop vs 75–91%).

---

## Colab training

Open `notebooks/DefectAI_Training.ipynb` in Google Colab with a **T4 GPU runtime**.

The notebook handles:
- Kaggle dataset download (enter token via `getpass`)
- Dataset conversion
- B0 / M1 / M2 / M3 training
- Saving weights to Google Drive or local download

---

## AI use log

| Date | Tool | Used for |
|------|------|----------|
| 2026-11-28 | Claude Code | Project scaffold, all scripts, Colab notebook |
| 2026-11-29 | Claude Code | Robustness eval, plots, error analysis script, README |

All generated code reviewed and tested by the team.

---

## References

- Song, K. and Yan, Y. NEU surface defect database, Northeastern University. IEEE DataPort DOI: 10.21227/j84r-f770
- Wang, A. et al. YOLOv11: An Overview of the Key Architectural Enhancements. arXiv:2410.17725 (2024).
- Ultralytics YOLO11 documentation: https://docs.ultralytics.com
