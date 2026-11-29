"""
prepare_dataset.py
Converts a local copy of NEU-DET (Pascal VOC XML) to YOLO format and creates a
70/15/15 train/val/test split, stratified by class.

This is the only split definition in the project: training (Colab notebook) and
every evaluation script must use its output. The file order and random seed are
part of that definition, so changing them invalidates the trained models' scores.

Usage:
    python scripts/prepare_dataset.py --src data/raw/NEU-DET --dst data/processed
"""

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}
IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp"]


def parse_voc_xml(xml_path: Path, img_w: int = 200, img_h: int = 200):
    """Return list of (class_idx, cx, cy, w, h) normalised to [0,1]."""
    labels = []
    for obj in ET.parse(xml_path).getroot().findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASS_MAP:
            continue
        box = obj.find("bndbox")
        xmin, ymin, xmax, ymax = (float(box.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        labels.append((
            CLASS_MAP[name],
            (xmin + xmax) / 2 / img_w, (ymin + ymax) / 2 / img_h,
            (xmax - xmin) / img_w, (ymax - ymin) / img_h,
        ))
    return labels


def collect_samples(src: Path):
    """One (image, labels) sample per XML file, grouped by the first box's class."""
    images = {}
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() in IMAGE_EXTS:
            images.setdefault(path.stem, path)

    by_class = defaultdict(list)
    for xml_path in sorted(src.rglob("*.xml")):
        labels = parse_voc_xml(xml_path)
        image = images.get(xml_path.stem)
        if not labels or image is None:
            print(f"  [WARN] no image or labels for {xml_path.name}, skipping")
            continue
        by_class[CLASS_NAMES[labels[0][0]]].append((image, labels))
    return by_class


def stratified_split(by_class, train_r=0.70, val_r=0.15, seed=42):
    random.seed(seed)
    splits = {"train": [], "val": [], "test": []}
    for items in by_class.values():
        random.shuffle(items)
        n_train, n_val = int(len(items) * train_r), int(len(items) * val_r)
        splits["train"] += items[:n_train]
        splits["val"] += items[n_train:n_train + n_val]
        splits["test"] += items[n_train + n_val:]
    return splits


def write_split(name: str, items, dst: Path):
    img_dir, lbl_dir = dst / "images" / name, dst / "labels" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for image, labels in items:
        shutil.copy(image, img_dir / image.name)
        lines = [f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in labels]
        (lbl_dir / f"{image.stem}.txt").write_text("".join(lines))
    print(f"  {name:5s}: {len(items)} images")


def main(src: str, dst: str):
    src, dst = Path(src), Path(dst)
    if (dst / "images").exists():
        raise SystemExit(f"{dst}/images already exists. Move it away first so old files cannot mix in.")

    by_class = collect_samples(src)
    total = sum(len(v) for v in by_class.values())
    print(f"[INFO] {total} labelled images across {len(by_class)} classes")

    splits = stratified_split(by_class)
    stems = [image.stem for items in splits.values() for image, _ in items]
    if len(stems) != len(set(stems)):
        raise SystemExit("An image appears more than once across the splits.")

    for name, items in splits.items():
        write_split(name, items, dst)

    (dst / "dataset.yaml").write_text(
        f"path: {dst.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES}\n"
    )
    print(f"[INFO] Wrote {dst / 'dataset.yaml'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/raw/NEU-DET", help="Path to raw NEU-DET folder")
    parser.add_argument("--dst", default="data/processed", help="Output path for YOLO dataset")
    args = parser.parse_args()
    main(args.src, args.dst)
