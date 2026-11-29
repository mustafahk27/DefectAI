"""
confusion_and_curves.py
Generates confusion matrices and precision-recall curves for a trained model
on the clean test split.

Curves use every prediction. Confusion matrices count only predictions with
confidence >= 0.25, the threshold used by the error analysis.

Usage:
    python scripts/confusion_and_curves.py --model M1
    python scripts/confusion_and_curves.py --model all
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from ultralytics import YOLO

WEIGHTS_MAP = {
    "B0": "yolo11n.pt",
    "M1": "models/M1/weights/best.pt",
    "M2": "models/M2/weights/best.pt",
    "M3": "models/M3/weights/best.pt",
    "M3_early": "models/M3_early/weights/best.pt",
}


MATRIX_CONF = 0.25


def run(model_id: str):
    w = WEIGHTS_MAP.get(model_id)
    if not Path(w).exists() and model_id != "B0":
        print(f"[SKIP] {w} not found — train {model_id} first.")
        return

    model = YOLO(w)
    out_dir = Path(f"results/confusion_matrices/{model_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{model_id}] Generating confusion matrix and PR curves ...")
    model.val(
        data     = "data/processed/dataset.yaml",
        split    = "test",
        imgsz    = 640,
        batch    = 16,
        plots    = True,            # saves confusion_matrix.png, PR_curve.png etc.
        save_dir = str(out_dir),
        verbose  = False,
    )

    with tempfile.TemporaryDirectory() as tmp:
        model.val(data="data/processed/dataset.yaml", split="test", imgsz=640, batch=16,
                  conf=MATRIX_CONF, plots=True, save_dir=tmp, verbose=False)
        for name in ("confusion_matrix.png", "confusion_matrix_normalized.png"):
            shutil.copy(Path(tmp) / name, out_dir / name)
    print(f"  Plots saved in {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="M1", choices=["B0","M1","M2","M3","M3_early","all"])
    args = parser.parse_args()

    ids = ["B0","M1","M2","M3","M3_early"] if args.model == "all" else [args.model]
    for mid in ids:
        run(mid)


if __name__ == "__main__":
    main()
