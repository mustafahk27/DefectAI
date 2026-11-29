"""
evaluate.py
Evaluates one or all models on clean test, all degraded splits, and own images.
Saves per-split metrics to results/metrics/ and generates plots.

Usage:
    python scripts/evaluate.py --model M1
    python scripts/evaluate.py --model all
    python scripts/evaluate.py --model M1 --split test          # clean test only
    python scripts/evaluate.py --model B0 --weights yolo11n.pt  # pretrained baseline
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

DEGRADATION_TYPES  = ["brightness", "blur", "noise", "jpeg"]
DEGRADATION_LEVELS = [1, 2, 3]

WEIGHTS_MAP = {
    "B0": "yolo11n.pt",
    "M1": "models/M1/weights/best.pt",
    "M2": "models/M2/weights/best.pt",
    "M3": "models/M3/weights/best.pt",
    "M3_early": "models/M3_early/weights/best.pt",
}


def load_model(model_id: str, weights_override: str = None) -> YOLO:
    w = weights_override or WEIGHTS_MAP.get(model_id, f"models/{model_id}/weights/best.pt")
    print(f"[{model_id}] Loading weights: {w}")
    return YOLO(w)


def build_temp_yaml(img_dir: Path, label_dir: Path, out_yaml: Path):
    content = f"""path: {out_yaml.parent.resolve()}
train: .
val:   .
test:  images/split

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
    # Ultralytics val() needs a yaml with absolute test path
    content = f"""path: /
train: {img_dir.resolve()}
val:   {img_dir.resolve()}
test:  {img_dir.resolve()}

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
    out_yaml.write_text(content)
    return out_yaml


def run_val(model: YOLO, img_dir: Path, label_dir: Path, split_name: str, tmp_dir: Path):
    """Run validation on a single image directory and return metrics dict."""
    yaml_path = tmp_dir / f"{split_name}.yaml"
    build_temp_yaml(img_dir, label_dir, yaml_path)

    results = model.val(
        data   = str(yaml_path),
        split  = "test",
        imgsz  = 640,
        batch  = 16,
        verbose= False,
        save_json  = False,
        plots      = False,
    )

    metrics = {
        "split":       split_name,
        "precision":   float(results.box.mp),
        "recall":      float(results.box.mr),
        "mAP50":       float(results.box.map50),
        "mAP50_95":    float(results.box.map),
    }
    # Per-class mAP50
    if hasattr(results.box, "ap_class_index"):
        for idx, cls_idx in enumerate(results.box.ap_class_index):
            cls_name = CLASS_NAMES[int(cls_idx)]
            metrics[f"mAP50_{cls_name}"] = float(results.box.ap50[idx])
    return metrics


def evaluate_model(model_id: str, weights_override: str, out_dir: Path, splits: list):
    model = load_model(model_id, weights_override)
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []

    for split in splits:
        if split == "test":
            img_dir = Path("data/processed/images/test")
            lbl_dir = Path("data/processed/labels/test")
        elif split == "own":
            img_dir = Path("data/own_images/images")
            lbl_dir = Path("data/own_images/labels")
        else:
            img_dir = Path(f"data/degraded/images/{split}")
            lbl_dir = Path(f"data/degraded/labels/{split}")

        if not img_dir.exists():
            print(f"  [SKIP] {split}: {img_dir} not found")
            continue

        print(f"  Evaluating on '{split}' ...")
        m = run_val(model, img_dir, lbl_dir, split, tmp_dir)
        all_metrics.append(m)
        print(f"    P={m['precision']:.3f}  R={m['recall']:.3f}  mAP50={m['mAP50']:.3f}  mAP50:95={m['mAP50_95']:.3f}")

    df = pd.DataFrame(all_metrics)
    csv_path = out_dir / f"{model_id}_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved metrics to {csv_path}")

    return df


def plot_robustness(results_dir: Path, model_ids: list):
    """Plot mAP50 vs degradation level for each degradation type and model."""
    out_dir = Path("results/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    for deg in DEGRADATION_TYPES:
        fig, ax = plt.subplots(figsize=(7, 4))
        for mid in model_ids:
            csv_path = results_dir / f"{mid}_metrics.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            vals = []
            for lvl in DEGRADATION_LEVELS:
                split = f"{deg}_L{lvl}"
                row = df[df["split"] == split]
                vals.append(float(row["mAP50"].iloc[0]) if len(row) else np.nan)
            ax.plot(DEGRADATION_LEVELS, vals, marker="o", label=mid)

        # Also plot clean baseline
        for mid in model_ids:
            csv_path = results_dir / f"{mid}_metrics.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            clean = df[df["split"] == "test"]
            if len(clean):
                ax.axhline(float(clean["mAP50"].iloc[0]), linestyle="--", alpha=0.5, label=f"{mid} clean")

        ax.set_xlabel("Degradation Level")
        ax.set_ylabel("mAP@0.5")
        ax.set_title(f"Robustness: {deg}")
        ax.set_xticks(DEGRADATION_LEVELS)
        ax.set_xticklabels(["L1 (mild)", "L2 (medium)", "L3 (severe)"])
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = out_dir / f"robustness_{deg}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved {path}")


def build_all_splits():
    splits = ["test"]
    for deg in DEGRADATION_TYPES:
        for lvl in DEGRADATION_LEVELS:
            splits.append(f"{deg}_L{lvl}")
    splits.append("own")
    return splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="M1", choices=["B0","M1","M2","M3","M3_early","all"])
    parser.add_argument("--weights", default=None,  help="Override weights path")
    parser.add_argument("--split",   default=None,  help="Evaluate a single split only")
    parser.add_argument("--robustness-plot", action="store_true")
    args = parser.parse_args()

    out_dir = Path("results/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = [args.split] if args.split else build_all_splits()

    models_to_eval = ["B0","M1","M2","M3","M3_early"] if args.model == "all" else [args.model]
    for mid in models_to_eval:
        print(f"\n{'='*60}\n[{mid}] Evaluation\n{'='*60}")
        evaluate_model(mid, args.weights if mid == args.model else None, out_dir, splits)

    if args.robustness_plot or args.model == "all":
        print("\n[INFO] Generating robustness plots ...")
        plot_robustness(out_dir, models_to_eval)


if __name__ == "__main__":
    main()
