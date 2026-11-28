"""
error_analysis.py  (Moiz's script)
Runs inference on the test split, collects false positives and false negatives,
tags each by likely cause, and saves a summary CSV + example images.

Error cause tags:
  FP:
    fp_low_contrast   – detection box in low-contrast background texture
    fp_misclass       – defect detected but wrong class (e.g. scratch → crazing)
    fp_duplicate      – two overlapping boxes for one defect
  FN:
    fn_small          – defect area < 5% of image area
    fn_low_contrast   – defect visually faint
    fn_missed         – no detection at all in image with ground-truth box

Usage:
    python scripts/error_analysis.py --model M3
    python scripts/error_analysis.py --model M1 --conf 0.25
"""

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

WEIGHTS_MAP = {
    "B0": "yolo11n.pt",
    "M1": "models/M1/weights/best.pt",
    "M2": "models/M2/weights/best.pt",
    "M3": "models/M3/weights/best.pt",
}

IOU_THRESHOLD  = 0.5
SMALL_AREA_THR = 0.05   # fraction of image area


def box_iou(b1, b2):
    """b1, b2: (x1,y1,x2,y2)"""
    xi1 = max(b1[0], b2[0]); yi1 = max(b1[1], b2[1])
    xi2 = min(b1[2], b2[2]); yi2 = min(b1[3], b2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter / u if u > 0 else 0.0


def contrast_score(img_gray, x1, y1, x2, y2):
    """Std dev of pixel values in the box — low = low contrast."""
    roi = img_gray[y1:y2, x1:x2]
    return float(np.std(roi)) if roi.size > 0 else 0.0


def read_labels(label_path: Path, img_w: int, img_h: int):
    """Return list of (class_idx, x1, y1, x2, y2) in pixels."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        x1 = int((cx - w/2) * img_w); y1 = int((cy - h/2) * img_h)
        x2 = int((cx + w/2) * img_w); y2 = int((cy + h/2) * img_h)
        boxes.append((cls, x1, y1, x2, y2))
    return boxes


def save_error_crop(img_bgr, box, out_path: Path, label: str):
    x1, y1, x2, y2 = box
    pad = 10
    h, w = img_bgr.shape[:2]
    crop = img_bgr[max(0,y1-pad):min(h,y2+pad), max(0,x1-pad):min(w,x2+pad)]
    cv2.putText(crop, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,255), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop)


def analyse(model_id: str, conf_thr: float, max_examples: int = 10):
    weights = WEIGHTS_MAP.get(model_id)
    model   = YOLO(weights)

    img_dir = Path("data/processed/images/test")
    lbl_dir = Path("data/processed/labels/test")
    out_dir = Path(f"results/error_analysis/{model_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    fp_counts = {"fp_low_contrast": 0, "fp_misclass": 0, "fp_duplicate": 0}
    fn_counts = {"fn_small": 0, "fn_low_contrast": 0, "fn_missed": 0}
    example_saved = 0

    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))

    for img_path in img_paths:
        img_bgr   = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_gray  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w      = img_bgr.shape[:2]
        img_area  = h * w

        label_path = lbl_dir / (img_path.stem + ".txt")
        gt_boxes   = read_labels(label_path, w, h)

        result  = model.predict(img_bgr, conf=conf_thr, verbose=False)[0]
        pred_boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                pred_boxes.append((cls, x1, y1, x2, y2, conf))

        # Match predictions to GT
        gt_matched   = [False] * len(gt_boxes)
        pred_matched = [False] * len(pred_boxes)

        for pi, (pcls, px1, py1, px2, py2, pconf) in enumerate(pred_boxes):
            best_iou, best_gi = 0.0, -1
            for gi, (gcls, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
                iou = box_iou((px1,py1,px2,py2), (gx1,gy1,gx2,gy2))
                if iou > best_iou:
                    best_iou, best_gi = iou, gi

            if best_iou >= IOU_THRESHOLD:
                pred_matched[pi] = True
                gt_matched[best_gi] = True
                gcls = gt_boxes[best_gi][0]
                if pcls != gcls:
                    tag = "fp_misclass"
                    fp_counts[tag] += 1
                    if example_saved < max_examples:
                        save_error_crop(img_bgr, (px1,py1,px2,py2),
                            out_dir / f"{tag}_{img_path.stem}.jpg",
                            f"pred:{CLASS_NAMES[pcls]} gt:{CLASS_NAMES[gcls]}")
                        example_saved += 1
                    rows.append({"image": img_path.name, "type": "FP", "tag": tag,
                                 "pred_cls": CLASS_NAMES[pcls], "gt_cls": CLASS_NAMES[gcls],
                                 "conf": round(pconf, 3), "iou": round(best_iou, 3)})
            else:
                # False positive with no matching GT
                ctr = contrast_score(img_gray, px1, py1, px2, py2)
                tag = "fp_low_contrast" if ctr < 15 else "fp_duplicate"
                fp_counts[tag] += 1
                if example_saved < max_examples:
                    save_error_crop(img_bgr, (px1,py1,px2,py2),
                        out_dir / f"{tag}_{img_path.stem}.jpg",
                        f"FP {CLASS_NAMES[pcls]} conf={pconf:.2f}")
                    example_saved += 1
                rows.append({"image": img_path.name, "type": "FP", "tag": tag,
                             "pred_cls": CLASS_NAMES[pcls], "gt_cls": "none",
                             "conf": round(pconf, 3), "iou": round(best_iou, 3)})

        # False negatives: unmatched GT boxes
        for gi, matched in enumerate(gt_matched):
            if matched:
                continue
            gcls, gx1, gy1, gx2, gy2 = gt_boxes[gi]
            box_area = (gx2-gx1) * (gy2-gy1)
            ctr = contrast_score(img_gray, gx1, gy1, gx2, gy2)
            if box_area / img_area < SMALL_AREA_THR:
                tag = "fn_small"
            elif ctr < 15:
                tag = "fn_low_contrast"
            else:
                tag = "fn_missed"
            fn_counts[tag] += 1
            if example_saved < max_examples:
                save_error_crop(img_bgr, (gx1,gy1,gx2,gy2),
                    out_dir / f"{tag}_{img_path.stem}.jpg",
                    f"FN {CLASS_NAMES[gcls]}")
                example_saved += 1
            rows.append({"image": img_path.name, "type": "FN", "tag": tag,
                         "pred_cls": "none", "gt_cls": CLASS_NAMES[gcls],
                         "conf": 0, "iou": 0})

    # Save CSV
    csv_path = out_dir / "error_log.csv"
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print(f"\n[{model_id}] Error analysis complete")
    print(f"  Total errors: {len(rows)}")
    print(f"  FP breakdown: {fp_counts}")
    print(f"  FN breakdown: {fn_counts}")
    print(f"  CSV: {csv_path}")
    print(f"  Example crops: {out_dir}/")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="M3", choices=["B0","M1","M2","M3"])
    parser.add_argument("--conf",  default=0.25, type=float)
    parser.add_argument("--max-examples", default=10, type=int)
    args = parser.parse_args()
    analyse(args.model, args.conf, args.max_examples)


if __name__ == "__main__":
    main()
