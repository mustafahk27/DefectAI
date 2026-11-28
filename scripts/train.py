"""
train.py
Trains all four model variants: B0, M1, M2, M3.

Usage:
    python scripts/train.py --model M1          # train one
    python scripts/train.py --model all         # train all in sequence
    python scripts/train.py --model M3 --aug    # M3 with degradation augmentation
"""

import argparse
import os
from pathlib import Path

from ultralytics import YOLO

DATASET_YAML = "data/processed/dataset.yaml"
RESULTS_DIR  = Path("models")

MODEL_CONFIGS = {
    "B0": {
        "weights":    "yolo11n.pt",   # COCO pretrained, no fine-tuning
        "epochs":     0,
        "desc":       "COCO-pretrained baseline (no fine-tuning)",
        "finetune":   False,
    },
    "M1": {
        "weights":    "yolo11n.pt",
        "epochs":     100,
        "desc":       "YOLO11n fine-tuned on NEU-DET",
        "finetune":   True,
    },
    "M2": {
        "weights":    "yolo11s.pt",
        "epochs":     100,
        "desc":       "YOLO11s fine-tuned on NEU-DET",
        "finetune":   True,
    },
    "M3": {
        "weights":    None,           # set at runtime to best of M1/M2
        "epochs":     100,
        "desc":       "Best of M1/M2 retrained with degradation augmentation",
        "finetune":   True,
        "aug":        True,
    },
}

TRAIN_DEFAULTS = dict(
    imgsz      = 640,
    batch      = 16,
    workers    = 2,
    patience   = 20,
    exist_ok   = True,
    plots      = True,
    val        = True,
    save       = True,
    device     = 0,          # GPU 0; falls back to CPU automatically
)

DEGRADATION_AUG = dict(
    # Built-in Ultralytics augmentation params that approximate degradations
    degrees    = 5.0,
    translate  = 0.05,
    scale      = 0.3,
    shear      = 2.0,
    perspective= 0.0003,
    flipud     = 0.1,
    fliplr     = 0.5,
    mosaic     = 0.5,
    mixup      = 0.1,
    # brightness / contrast variation (simulate darkness)
    hsv_v      = 0.6,
    hsv_s      = 0.3,
    # blur simulation via copy-paste / erasing
    erasing    = 0.3,
    copy_paste = 0.1,
)


def get_best_weights(m1_dir: Path, m2_dir: Path) -> str:
    """Return path to best.pt from whichever of M1/M2 had higher val mAP50."""
    import csv

    def read_map50(run_dir: Path):
        results_csv = run_dir / "results.csv"
        if not results_csv.exists():
            return 0.0
        with open(results_csv) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return 0.0
        # Column name varies slightly; find anything with 'mAP50' and not '95'
        col = next((k for k in rows[0] if "mAP50" in k and "95" not in k), None)
        if col is None:
            return 0.0
        return max(float(r[col]) for r in rows)

    m1_map = read_map50(m1_dir)
    m2_map = read_map50(m2_dir)
    print(f"  M1 best mAP50={m1_map:.4f}  M2 best mAP50={m2_map:.4f}")
    winner = m1_dir if m1_map >= m2_map else m2_dir
    print(f"  Using weights from {winner.name} for M3")
    return str(winner / "weights" / "best.pt")


def train_model(model_id: str, use_aug: bool = False):
    cfg = MODEL_CONFIGS[model_id]
    print(f"\n{'='*60}")
    print(f"[{model_id}] {cfg['desc']}")
    print(f"{'='*60}")

    if model_id == "B0":
        # B0: just evaluate the pretrained model directly, no training
        print("[B0] No training. Run evaluate.py with --weights yolo11n.pt for baseline scores.")
        return

    weights = cfg["weights"]
    if model_id == "M3":
        m1_dir = RESULTS_DIR / "M1"
        m2_dir = RESULTS_DIR / "M2"
        weights = get_best_weights(m1_dir, m2_dir)

    model = YOLO(weights)

    train_kwargs = dict(
        **TRAIN_DEFAULTS,
        data    = DATASET_YAML,
        epochs  = cfg["epochs"],
        name    = model_id,
        project = str(RESULTS_DIR),
    )

    if use_aug or cfg.get("aug", False):
        train_kwargs.update(DEGRADATION_AUG)
        print("[INFO] Degradation augmentation enabled")

    model.train(**train_kwargs)
    print(f"[{model_id}] Training complete. Weights at models/{model_id}/weights/best.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="M1", choices=["B0","M1","M2","M3","all"])
    parser.add_argument("--aug",     action="store_true", help="Enable degradation augmentation (for M3)")
    parser.add_argument("--dataset", default=DATASET_YAML, help="Path to dataset.yaml")
    args = parser.parse_args()

    global DATASET_YAML
    DATASET_YAML = args.dataset

    if args.model == "all":
        for mid in ["B0", "M1", "M2", "M3"]:
            train_model(mid, use_aug=(mid == "M3"))
    else:
        train_model(args.model, use_aug=args.aug)


if __name__ == "__main__":
    main()
