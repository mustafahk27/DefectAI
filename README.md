# DefectAI – Industrial Surface Defect Detection

Fine-tuned YOLO11 for detecting six types of steel surface defects from the NEU-DET dataset,
with a robustness evaluation across four image degradation types at three severity levels.

**Team:** Mustafa Hussain Khan, Syed Attique, Moiz

---

## Quick start (run the demo)

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mustafahk27/DefectAI.git
cd DefectAI
uv venv .venv --python 3.11
source .venv/bin/activate      # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

Without uv, run `pip install -r requirements.txt` inside a Python 3.11 virtual environment.

The trained weights are not in git. Get `DefectAI_weights.zip` from the team's Google Drive share and unzip it inside the project folder, so the files land in `models/`:

```bash
unzip ~/Downloads/DefectAI_weights.zip
python demo/app.py
```

Opens at **http://localhost:7860**. Click one of the sample images or upload your own, then "Detect Defects". Without the weights the demo falls back to a COCO model that cannot detect steel defects, so check that the first line printed names `models/M3/weights/best.pt`.

---

## Project structure

```
DefectAI/
├── data/                         ← not tracked
│   ├── raw/NEU-DET/              ← downloaded dataset
│   ├── processed/                ← YOLO-format splits (generated)
│   └── degraded/                 ← degraded test sets (generated)
├── models/{M1,M2,M3,M3_early}/   ← weights, not tracked (download from Drive)
├── results/                      ← metrics CSVs, plots, confusion matrices, error analysis
├── scripts/
│   ├── download_dataset.py       ← fetch NEU-DET from Kaggle
│   ├── prepare_dataset.py        ← the one train/val/test split used everywhere
│   ├── train.py                  ← train M1 / M2 / M3
│   ├── generate_degradations.py  ← create degraded test copies
│   ├── evaluate.py               ← metrics for every model and test set
│   ├── confusion_and_curves.py   ← confusion matrices and PR curves
│   ├── analyze_results.py        ← plots from the CSVs
│   ├── error_analysis.py         ← tag false positives and false negatives
│   ├── build_report.py           ← report.md → PDF
│   └── build_slides.py           ← results → slides
├── demo/app.py                   ← Gradio demo
├── api/server.py                 ← FastAPI server for the phone app
├── mobile/                       ← React Native (Expo) phone app
├── notebooks/                    ← Colab training and M3 retraining
├── report/                       ← report source, PDF and slides
├── PROJECT.md                    ← status tracker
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

## Full pipeline (from scratch)

### 1. Download and prepare the dataset

```bash
python scripts/download_dataset.py    # needs a Kaggle token: KAGGLE_API_TOKEN or ~/.kaggle/access_token
python scripts/prepare_dataset.py     # 1260 / 270 / 270 images, stratified, seed 42
```

`prepare_dataset.py` refuses to run if `data/processed/images` already exists, so old files cannot mix into a new split.

### 2. Train (GPU)

Run `notebooks/DefectAI_Training.ipynb` in Google Colab with a T4 runtime, or locally:

```bash
python scripts/train.py --model M1
python scripts/train.py --model M2
python scripts/train.py --model M3
```

M3 starts from the better of M1 and M2 on validation and adds darkening, blur, noise and JPEG augmentation. `M3_early` is an older run without that augmentation, kept for comparison. To retrain only M3, upload `colab_m3_bundle.zip` to `notebooks/DefectAI_M3_Retrain.ipynb`. The bundle is a local file, not tracked in git.

### 3. Evaluate and report

```bash
python scripts/generate_degradations.py
python scripts/evaluate.py --model all
python scripts/confusion_and_curves.py --model all
python scripts/analyze_results.py
python scripts/error_analysis.py --model M3
python scripts/build_report.py        # needs Google Chrome
python scripts/build_slides.py
```

---

## Demos

Gradio, at http://localhost:7860:

```bash
python demo/app.py
```

Phone app (phone and laptop on the same Wi-Fi, Node 22, Expo Go on the phone). Start the server from the project folder:

```bash
python api/server.py
```

Then, in a second terminal:

```bash
cd mobile
nvm use
npm install
npx expo start
```

---

## Results (270 held-out test images)

| Model | Description | mAP@0.5 | mAP@0.5:0.95 | Mean mAP@0.5 on 12 degraded sets |
|-------|-------------|---------|--------------|----------------------------------|
| B0 | YOLO11n, COCO only | 0.004 | 0.002 | not applicable |
| M1 | YOLO11n fine-tuned | 0.766 | **0.437** | 0.392 |
| M2 | YOLO11s fine-tuned | 0.755 | 0.430 | 0.359 |
| M3 | M2 plus corruption augmentation | 0.736 | 0.426 | **0.618** |
| M3-early | M1 trained further, no corruption augmentation | **0.778** | 0.410 | 0.426 |

### Loss in mAP@0.5 at the strongest level (L3)

| Degradation | M1 | M2 | M3 | M3-early |
|-------------|----|----|----|----------|
| brightness | 85.9% | 87.9% | **61.9%** | 83.7% |
| blur | 67.7% | 73.0% | **25.7%** | 64.8% |
| noise | 90.9% | 88.2% | **38.1%** | 95.3% |
| jpeg | 79.2% | 91.1% | **11.2%** | 54.2% |

M3 was trained on the same four corruption families it is tested on, and there is one run per model; see the report.

---

## AI use log

| Date | Tool | Used for |
|------|------|----------|
| 2026-11-28 | Claude Code | Project scaffold, scripts, Colab notebook |
| 2026-11-29 | Claude Code | Evaluation runs, plots, first report draft, API server, phone app |
| 2026-11-29 | Claude Code | Audit and fix of a mismatched evaluation split, error analysis, report, slides |
| 2026-11-29 | Claude Code | Corruption augmentation, checks and evaluation of the retrained M3 |
| 2026-11-29 | Claude Code | Fresh-clone setup check, reference and licence check, requirements and demo fixes, new app screenshots |

---

## References

- Song, K. and Yan, Y. A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects. Applied Surface Science 285 (2013), 858-864.
- He, Y., Song, K., Meng, Q. and Yan, Y. An end-to-end steel surface defect detection approach via fusing multiple hierarchical features. IEEE Transactions on Instrumentation and Measurement 69(4) (2020), 1493-1504.
- NEU surface defect database, Northeastern University: http://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm (no licence stated). IEEE DataPort DOI: 10.21227/j84r-f770
- Khanam, R. and Hussain, M. YOLOv11: An Overview of the Key Architectural Enhancements. arXiv:2410.17725 (2024).
- Ultralytics YOLO11: https://docs.ultralytics.com
