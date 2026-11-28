"""
download_dataset.py
Downloads NEU-DET from Kaggle using the Kaggle API.

SETUP (one-time):
  1. pip install kaggle
  2. Go to https://www.kaggle.com/settings → Account → Create New Token
     This downloads kaggle.json — place it at ~/.kaggle/kaggle.json
     (macOS/Linux) or %USERPROFILE%\.kaggle\kaggle.json (Windows)
  3. chmod 600 ~/.kaggle/kaggle.json   (macOS/Linux only)

Then run:
  python scripts/download_dataset.py
"""

import os
import subprocess
import sys
import zipfile
from pathlib import Path


DATASET_SLUG = "kaustubhdikshit/neu-surface-defect-database"
DST_DIR      = Path("data/raw/NEU-DET")


def check_kaggle():
    try:
        import kaggle  # noqa
        return True
    except ImportError:
        return False


def install_kaggle():
    print("[INFO] Installing kaggle ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle", "-q"])


def check_credentials():
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if not cred.exists():
        print("\n[ERROR] kaggle.json not found.")
        print("  1. Go to https://www.kaggle.com/settings → Account → Create New Token")
        print("  2. Move the downloaded kaggle.json to ~/.kaggle/kaggle.json")
        print("  3. Run: chmod 600 ~/.kaggle/kaggle.json")
        print("  4. Re-run this script.\n")
        sys.exit(1)


def download():
    DST_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DST_DIR / "neu-surface-defect-database.zip"

    print(f"[INFO] Downloading {DATASET_SLUG} ...")
    import kaggle
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(DATASET_SLUG, path=str(DST_DIR), unzip=False, quiet=False)

    # Find the downloaded zip
    zips = list(DST_DIR.glob("*.zip"))
    if not zips:
        print("[ERROR] No zip file found after download.")
        sys.exit(1)
    zip_path = zips[0]

    print(f"[INFO] Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DST_DIR)
    zip_path.unlink()

    # Print what we got
    print("\n[INFO] Contents of data/raw/NEU-DET/:")
    for p in sorted(DST_DIR.rglob("*"))[:30]:
        print(f"  {p.relative_to(DST_DIR)}")
    print("  ...")
    print("\n[INFO] Download complete. Now run:")
    print("  python scripts/prepare_dataset.py")


if __name__ == "__main__":
    if not check_kaggle():
        install_kaggle()
    check_credentials()
    download()
