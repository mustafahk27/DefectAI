"""
prepare_dataset.py
Downloads (or uses a local copy of) NEU-DET, converts annotations to YOLO format,
and creates a stratified 70/15/15 train/val/test split.

Usage:
    python scripts/prepare_dataset.py --src data/raw/NEU-DET --dst data/processed
"""

import argparse
import os
import shutil
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

# Class name → integer index (matches YOLO label convention)
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}


def parse_voc_xml(xml_path: Path, img_w: int = 200, img_h: int = 200):
    """Return list of (class_idx, cx, cy, w, h) normalised to [0,1]."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    labels = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASS_MAP:
            print(f"  [WARN] unknown class '{name}' in {xml_path.name}, skipping")
            continue
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        cx = (xmin + xmax) / 2.0 / img_w
        cy = (ymin + ymax) / 2.0 / img_h
        w  = (xmax - xmin) / img_w
        h  = (ymax - ymin) / img_h
        labels.append((CLASS_MAP[name], cx, cy, w, h))
    return labels


def write_yolo_label(label_path: Path, labels):
    with open(label_path, "w") as f:
        for cls, cx, cy, w, h in labels:
            f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def stratified_split(items_by_class, train_r=0.70, val_r=0.15, seed=42):
    """Split per-class lists and return three flat lists."""
    random.seed(seed)
    train, val, test = [], [], []
    for cls, items in items_by_class.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * train_r)
        n_val   = int(n * val_r)
        train += items[:n_train]
        val   += items[n_train:n_train + n_val]
        test  += items[n_train + n_val:]
    return train, val, test


def build_yolo_split(split_name, items, dst: Path):
    img_dir = dst / "images" / split_name
    lbl_dir = dst / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for img_path, lbl_path in items:
        shutil.copy(img_path, img_dir / img_path.name)
        shutil.copy(lbl_path, lbl_dir / lbl_path.name)
    print(f"  {split_name:5s}: {len(items)} images")


def main(src: str, dst: str):
    src = Path(src)
    dst = Path(dst)

    # NEU-DET layout: IMAGES/<class>/xxx.jpg  ANNOTATIONS/<class>/xxx.xml
    img_root = src / "IMAGES"
    ann_root = src / "ANNOTATIONS"

    if not img_root.exists():
        # Try alternative flat layout
        img_root = src
        ann_root = src
        print("[INFO] Trying flat layout (all images and XMLs in same folder)")

    # Collect per-class (image_path, label_path) pairs
    # We generate YOLO .txt files into a temporary labels dir first
    tmp_lbl = dst / "_tmp_labels"
    tmp_lbl.mkdir(parents=True, exist_ok=True)

    items_by_class = defaultdict(list)

    for cls_name in CLASS_NAMES:
        cls_img_dir = img_root / cls_name
        cls_ann_dir = ann_root / cls_name

        if not cls_img_dir.exists():
            # Maybe images are all in one folder named by prefix
            # (e.g. Cr_1.jpg for crazing)
            cls_img_dir = img_root
            cls_ann_dir = ann_root

        xml_files = sorted(cls_ann_dir.glob(f"*.xml")) if cls_ann_dir.exists() else []

        # Fallback: scan for XMLs with the class prefix
        if not xml_files:
            prefix = cls_name[:2].lower()
            xml_files = sorted(src.rglob(f"{prefix}_*.xml"))

        if not xml_files:
            # Last resort: match by class name in XML content
            xml_files = sorted(src.rglob("*.xml"))
            xml_files = [x for x in xml_files if cls_name in x.read_text()]

        for xml_path in xml_files:
            # Find matching image (same stem)
            stem = xml_path.stem
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                candidate = xml_path.parent / (stem + ext)
                if candidate.exists():
                    img_path = candidate
                    break
                # Also search one level up and in img_root
                for search_dir in [src, img_root, xml_path.parent.parent]:
                    candidate = search_dir / (stem + ext)
                    if candidate.exists():
                        img_path = candidate
                        break
                if img_path:
                    break

            if img_path is None:
                # Try recursive
                matches = list(src.rglob(stem + ".jpg")) + list(src.rglob(stem + ".bmp"))
                if matches:
                    img_path = matches[0]

            if img_path is None:
                print(f"  [WARN] no image for {xml_path.name}, skipping")
                continue

            labels = parse_voc_xml(xml_path)
            if not labels:
                continue

            lbl_path = tmp_lbl / (stem + ".txt")
            write_yolo_label(lbl_path, labels)

            # Determine class from first label (all boxes in NEU-DET are same class per image)
            primary_cls = CLASS_NAMES[labels[0][0]]
            items_by_class[primary_cls].append((img_path, lbl_path))

    total = sum(len(v) for v in items_by_class.values())
    print(f"\n[INFO] Found {total} labelled images across {len(items_by_class)} classes")
    for cls, items in items_by_class.items():
        print(f"  {cls}: {len(items)}")

    train_items, val_items, test_items = stratified_split(items_by_class)
    print(f"\n[INFO] Split sizes — train: {len(train_items)}, val: {len(val_items)}, test: {len(test_items)}")

    build_yolo_split("train", train_items, dst)
    build_yolo_split("val",   val_items,   dst)
    build_yolo_split("test",  test_items,  dst)

    # Write dataset.yaml
    yaml_content = f"""# NEU-DET YOLO dataset config
path: {dst.resolve()}
train: images/train
val:   images/val
test:  images/test

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
    yaml_path = dst / "dataset.yaml"
    yaml_path.write_text(yaml_content)
    print(f"\n[INFO] dataset.yaml written to {yaml_path}")

    # Cleanup tmp
    shutil.rmtree(tmp_lbl)
    print("[INFO] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/raw/NEU-DET", help="Path to raw NEU-DET folder")
    parser.add_argument("--dst", default="data/processed",   help="Output path for YOLO dataset")
    args = parser.parse_args()
    main(args.src, args.dst)
