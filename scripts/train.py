"""
train.py
Trains the model variants M1, M2 and M3 (B0 is the untrained COCO model).

Usage:
    python scripts/train.py --model M1
    python scripts/train.py --model M2
    python scripts/train.py --model M3                # needs M1 and M2 weights
    python scripts/train.py --model M3 --name M3_deg  # keep an earlier M3

Note on the submitted weights: the evaluated M3 was trained before the corruption
augmentation below existed (it used only Ultralytics' colour and geometric
settings, starting from M1). See report/report.md, section 3.
"""

import argparse
from pathlib import Path

import albumentations as A
import cv2
import torch
from ultralytics import YOLO

from generate_degradations import APPLY_FN

DATASET_YAML = "data/processed/dataset.yaml"
RESULTS_DIR  = Path("models")
NATIVE_SIZE  = 200  # NEU-DET image size; test degradations are applied at this size
IMAGE_SIZE   = 640

BASE_WEIGHTS = {"M1": "yolo11n.pt", "M2": "yolo11s.pt"}

TRAIN_DEFAULTS = dict(
    imgsz    = IMAGE_SIZE,
    batch    = 16,
    epochs   = 100,
    patience = 20,
    workers  = 2,
    exist_ok = True,
    plots    = True,
)

# Training severity ranges, spanning test levels L1 to L3.
SEVERITY = {
    "brightness": (0.1, 1.0),   # gamma
    "blur":       (0.5, 5.0),   # sigma in pixels
    "noise":      (5.0, 50.0),  # standard deviation
    "jpeg":       (10, 60),     # quality
}


class RandomCorruption(A.ImageOnlyTransform):
    """Applies one random test-style degradation at the dataset's native resolution."""

    def __init__(self, p: float = 0.5):
        super().__init__(p=p)

    def apply(self, img, **params):
        kind = self.py_random.choice(list(SEVERITY))
        level = self.py_random.uniform(*SEVERITY[kind])
        height, width = img.shape[:2]
        scale = NATIVE_SIZE / IMAGE_SIZE
        small = cv2.resize(img, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        if kind == "jpeg":
            level = int(level)
        out = APPLY_FN[kind](small, level)
        return cv2.resize(out, (width, height), interpolation=cv2.INTER_LINEAR)


def best_val_map50(weights: Path) -> float:
    """Validation mAP50 stored in a checkpoint when it was saved."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    return float(checkpoint["train_metrics"]["metrics/mAP50(B)"])


def m3_base_weights() -> str:
    """The better of M1 and M2 on the validation split (never the test split)."""
    candidates = {m: RESULTS_DIR / m / "weights" / "best.pt" for m in ("M1", "M2")}
    missing = [str(p) for p in candidates.values() if not p.exists()]
    if missing:
        raise SystemExit(f"M3 needs these weights first: {', '.join(missing)}")
    scores = {m: best_val_map50(p) for m, p in candidates.items()}
    winner = max(scores, key=scores.get)
    print(f"[M3] Validation mAP50 {scores}; starting from {winner}")
    return str(candidates[winner])


def train_model(model_id: str, data: str, name: str = None):
    kwargs = dict(TRAIN_DEFAULTS, data=data, project=str(RESULTS_DIR.resolve()), name=name or model_id)
    if model_id == "M3":
        weights = m3_base_weights()
        kwargs["augmentations"] = [RandomCorruption(p=0.5)]
    else:
        weights = BASE_WEIGHTS[model_id]

    YOLO(weights).train(**kwargs)
    print(f"[{model_id}] Done. Weights at {RESULTS_DIR / kwargs['name'] / 'weights' / 'best.pt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="M1", choices=["M1", "M2", "M3"])
    parser.add_argument("--name",    default=None, help="Output folder name under models/")
    parser.add_argument("--dataset", default=DATASET_YAML, help="Path to dataset.yaml")
    args = parser.parse_args()
    train_model(args.model, args.dataset, args.name)


if __name__ == "__main__":
    main()
