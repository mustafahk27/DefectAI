"""
generate_degradations.py
Applies four degradation types at three severity levels to the NEU-DET test split.
Outputs are stored as separate YOLO-compatible test sets (images only; labels are shared).

Degradation types:
  brightness  – gamma darkening  (levels: 0.4, 0.25, 0.1)
  blur        – Gaussian blur     (levels: σ=1, 3, 5)
  noise       – Gaussian noise    (levels: std=10, 25, 50)
  jpeg        – JPEG compression  (levels: quality=50, 25, 10)

Usage:
    python scripts/generate_degradations.py \
        --src data/processed/images/test \
        --dst data/degraded
"""

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np


DEGRADATIONS = {
    "brightness": [0.4, 0.25, 0.1],      # gamma values (< 1 = darker)
    "blur":       [1,   3,    5  ],       # Gaussian sigma
    "noise":      [10,  25,   50 ],       # std dev of Gaussian noise
    "jpeg":       [50,  25,   10 ],       # JPEG quality
}


def apply_brightness(img: np.ndarray, gamma: float) -> np.ndarray:
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, table)


def apply_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    ksize = int(sigma * 6) | 1   # odd kernel
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def apply_noise(img: np.ndarray, std: float) -> np.ndarray:
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def apply_jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
    _, buf = cv2.imencode(".jpg", img, encode_param)
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


APPLY_FN = {
    "brightness": apply_brightness,
    "blur":       apply_blur,
    "noise":      apply_noise,
    "jpeg":       apply_jpeg,
}


def process_split(src_dir: Path, dst_root: Path):
    img_paths = sorted(src_dir.glob("*.jpg")) + sorted(src_dir.glob("*.png")) + sorted(src_dir.glob("*.bmp"))
    print(f"[INFO] Found {len(img_paths)} test images in {src_dir}")

    np.random.seed(42)
    for deg_name, levels in DEGRADATIONS.items():
        for level_idx, level in enumerate(levels):
            split_name = f"{deg_name}_L{level_idx+1}"
            out_dir = dst_root / "images" / split_name
            out_dir.mkdir(parents=True, exist_ok=True)

            for img_path in img_paths:
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    print(f"  [WARN] Could not read {img_path.name}")
                    continue

                # Convert to 3-channel for consistent processing, then back
                img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                degraded = APPLY_FN[deg_name](img_bgr, level)
                degraded_gray = cv2.cvtColor(degraded, cv2.COLOR_BGR2GRAY)

                # PNG so that no second round of compression is added to the degradation
                out_path = out_dir / f"{img_path.stem}.png"
                cv2.imwrite(str(out_path), degraded_gray)

            print(f"  {split_name}: {len(img_paths)} images written")

    print("[INFO] Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/processed/images/test", help="Clean test images dir")
    parser.add_argument("--dst", default="data/degraded",              help="Output root dir")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    # Also symlink / copy labels so evaluate.py can find them
    label_src = Path(args.src).parent.parent / "labels" / "test"
    for deg_name, levels in DEGRADATIONS.items():
        for level_idx in range(len(levels)):
            split_name = f"{deg_name}_L{level_idx+1}"
            lbl_dst = dst / "labels" / split_name
            lbl_dst.mkdir(parents=True, exist_ok=True)
            if label_src.exists():
                for lbl in label_src.glob("*.txt"):
                    dest = lbl_dst / lbl.name
                    if not dest.exists():
                        shutil.copy(lbl, dest)

    process_split(src, dst)


if __name__ == "__main__":
    main()
