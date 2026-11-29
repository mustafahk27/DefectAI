"""
error_analysis.py
Matches a model's test-split predictions to the ground truth and tags every
false positive and false negative with a cause.

Predictions are matched one-to-one, highest confidence first, to a ground-truth
box of the same class with IoU >= 0.5. Everything left over is an error.

  False positives
    fp_duplicate     same class, IoU >= 0.5 with a box that is already matched
    fp_wrong_class   IoU >= 0.5 with a box of another class
    fp_poor_box      0.1 <= IoU < 0.5 with some box (right area, wrong extent)
    fp_background    IoU < 0.1 with every box

  False negatives (first rule that applies)
    fn_wrong_class   a prediction of another class overlaps it (IoU >= 0.5)
    fn_poor_box      an unmatched prediction overlaps it (IoU >= 0.1)
    fn_small         box covers less than 5% of the image
    fn_low_contrast  grey-level standard deviation inside the box below 15
    fn_missed        none of the above

Usage:
    python scripts/error_analysis.py --model M3
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

WEIGHTS_MAP = {m: f"models/{m}/weights/best.pt" for m in ("M1", "M2", "M3", "M3_early")}

MATCH_IOU      = 0.5
NEAR_IOU       = 0.1
SMALL_AREA_THR = 0.05
CONTRAST_THR   = 15


def box_iou(a, b):
    """a, b: (x1, y1, x2, y2)"""
    inter = (max(0, min(a[2], b[2]) - max(a[0], b[0])) *
             max(0, min(a[3], b[3]) - max(a[1], b[1])))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_labels(path: Path, width: int, height: int):
    """Return unique (class_idx, (x1, y1, x2, y2)) in pixels."""
    boxes = []
    for line in dict.fromkeys(path.read_text().split("\n")):
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()[:5]
        cx, cy, w, h = float(cx)*width, float(cy)*height, float(w)*width, float(h)*height
        boxes.append((int(cls), (cx - w/2, cy - h/2, cx + w/2, cy + h/2)))
    return boxes


def classify_errors(preds, truths, gray):
    """preds: (cls, box, conf) sorted by confidence. truths: (cls, box)."""
    matched_truth, matched_pred = set(), {}
    for pi, (cls, box, _) in enumerate(preds):
        options = [(box_iou(box, t_box), ti) for ti, (t_cls, t_box) in enumerate(truths)
                   if t_cls == cls and ti not in matched_truth]
        best_iou, best = max(options, default=(0.0, None))
        if best_iou >= MATCH_IOU:
            matched_truth.add(best)
            matched_pred[pi] = best

    errors = []
    for pi, (cls, box, conf) in enumerate(preds):
        if pi in matched_pred:
            continue
        overlaps = [(box_iou(box, t_box), t_cls) for t_cls, t_box in truths]
        best_iou, best_cls = max(overlaps, default=(0.0, None))
        if any(iou >= MATCH_IOU and t_cls == cls for iou, t_cls in overlaps):
            tag = "fp_duplicate"
        elif best_iou >= MATCH_IOU:
            tag = "fp_wrong_class"
        elif best_iou >= NEAR_IOU:
            tag = "fp_poor_box"
        else:
            tag = "fp_background"
        errors.append(dict(type="FP", tag=tag, pred_cls=CLASS_NAMES[cls],
                           gt_cls=CLASS_NAMES[best_cls] if best_iou >= NEAR_IOU else "none",
                           conf=round(conf, 3), iou=round(best_iou, 3), box=box))

    for ti, (cls, box) in enumerate(truths):
        if ti in matched_truth:
            continue
        wrong = [p for p in preds if p[0] != cls and box_iou(p[1], box) >= MATCH_IOU]
        near = [p for pi, p in enumerate(preds) if pi not in matched_pred and box_iou(p[1], box) >= NEAR_IOU]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        roi = gray[max(0, y1):y2, max(0, x1):x2]
        if wrong:
            tag = "fn_wrong_class"
        elif near:
            tag = "fn_poor_box"
        elif (box[2]-box[0]) * (box[3]-box[1]) / gray.size < SMALL_AREA_THR:
            tag = "fn_small"
        elif roi.size and np.std(roi) < CONTRAST_THR:
            tag = "fn_low_contrast"
        else:
            tag = "fn_missed"
        errors.append(dict(type="FN", tag=tag, pred_cls=CLASS_NAMES[wrong[0][0]] if wrong else "none",
                           gt_cls=CLASS_NAMES[cls], conf=0, iou=0, box=box))
    return errors, len(matched_pred)


def draw(gray, truths, preds, scale=3):
    """Ground truth in green, predictions in red."""
    img = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    for boxes, colour, thickness in ((truths, (40, 220, 80), 3), (preds, (255, 50, 50), 2)):
        for item in boxes:
            x1, y1, x2, y2 = (int(v * scale) for v in item[1])
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)
    return img


def save_figure(examples, title, path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4))
    for ax, name in zip(axes.flat, CLASS_NAMES):
        ax.axis("off")
        if name in examples:
            image, caption = examples[name]
            ax.imshow(image)
            ax.set_title(f"{name}\n{caption}", fontsize=9)
    fig.suptitle(f"{title} (green: ground truth, red: prediction)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyse(model_id: str, conf_thr: float):
    model = YOLO(WEIGHTS_MAP[model_id])
    img_dir, lbl_dir = Path("data/processed/images/test"), Path("data/processed/labels/test")
    out_dir = Path(f"results/error_analysis/{model_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    rows, correct, wrong = [], {}, {}
    true_positives = ground_truths = 0
    img_paths = sorted(img_dir.glob("*.jpg"))
    for img_path in img_paths:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        height, width = gray.shape
        truths = read_labels(lbl_dir / f"{img_path.stem}.txt", width, height)
        result = model.predict(str(img_path), conf=conf_thr, verbose=False)[0]
        preds = sorted(
            ((int(b.cls[0]), tuple(b.xyxy[0].tolist()), float(b.conf[0])) for b in result.boxes),
            key=lambda p: -p[2],
        )
        errors, matched = classify_errors(preds, truths, gray)
        true_positives += matched
        ground_truths += len(truths)
        for e in errors:
            e.pop("box")
            rows.append(dict(image=img_path.name, **e))

        # First fully correct and first failing image of each class, in file order.
        name = CLASS_NAMES[truths[0][0]]
        if not errors and name not in correct:
            correct[name] = (draw(gray, truths, preds), img_path.name)
        elif errors and name not in wrong:
            tags = ", ".join(f"{t} x{n}" for t, n in Counter(e["tag"] for e in errors).most_common(2))
            wrong[name] = (draw(gray, truths, preds), tags)

    with open(out_dir / "error_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "type", "tag", "pred_cls", "gt_cls", "conf", "iou"])
        writer.writeheader()
        writer.writerows(rows)

    # Rows are counted against the class the error is about.
    owner = lambda r: r["gt_cls"] if r["type"] == "FN" else r["pred_cls"]
    table = Counter((r["tag"], owner(r)) for r in rows)
    tags = sorted({r["tag"] for r in rows}, key=lambda t: (t[:2] != "fp", -sum(r["tag"] == t for r in rows)))
    with open(out_dir / "error_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "total", *CLASS_NAMES])
        for tag in tags:
            counts = [table[(tag, c)] for c in CLASS_NAMES]
            writer.writerow([tag, sum(counts), *counts])

    save_figure(correct, f"{model_id}: correct detections", out_dir / "examples_correct.png")
    save_figure(wrong, f"{model_id}: images with errors", out_dir / "examples_errors.png")

    fp = sum(r["type"] == "FP" for r in rows)
    print(f"[{model_id}] {len(img_paths)} images, {ground_truths} ground-truth boxes, conf={conf_thr}")
    print(f"  TP={true_positives}  FP={fp}  FN={len(rows) - fp}")
    print((out_dir / "error_summary.csv").read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="M3", choices=list(WEIGHTS_MAP))
    parser.add_argument("--conf",  default=0.25, type=float)
    args = parser.parse_args()
    analyse(args.model, args.conf)


if __name__ == "__main__":
    main()
