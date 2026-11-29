"""
download_dataset.py
Downloads NEU-DET from Kaggle using the Kaggle API.

SETUP (one-time):
  1. uv pip install -r requirements.txt
  2. Create an API token at https://www.kaggle.com/settings
  3. Give it to the script in one of these ways:
       export KAGGLE_API_TOKEN=<your token>
       or save the token in ~/.kaggle/access_token
     An older kaggle.json holding "username" and "key" in ~/.kaggle also works.
  Never put the token in a project file.

Then run:
  python scripts/download_dataset.py
"""

import sys
import zipfile
from pathlib import Path


DATASET_SLUG = "kaustubhdikshit/neu-surface-defect-database"
DST_DIR      = Path("data/raw/NEU-DET")


def download():
    # The kaggle package prints setup help and exits if it finds no credentials.
    try:
        import kaggle
    except ImportError as error:
        sys.exit(f"[ERROR] {error}. Run: uv pip install -r requirements.txt")
    kaggle.api.authenticate()

    DST_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading {DATASET_SLUG} ...")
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
    download()
