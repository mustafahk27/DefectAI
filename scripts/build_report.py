"""
build_report.py
Renders report/report.md to report/DefectAI_report.pdf using headless Chrome.

Usage:
    python scripts/build_report.py
    CHROME=/path/to/chrome python scripts/build_report.py
"""

import os
import subprocess
import tempfile
import time
from pathlib import Path

import markdown
from pypdf import PdfReader

SOURCE = Path("report/report.md")
OUTPUT = Path("report/DefectAI_report.pdf")
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

STYLE = """
@page { size: A4; margin: 17mm 17mm; @bottom-center { content: counter(page); font: 9pt Helvetica; } }
body  { font: 10.5pt/1.4 "Times New Roman", Georgia, serif; color: #111; }
h1    { font: bold 19pt/1.25 Helvetica, Arial, sans-serif; margin: 0 0 6pt; }
h2    { font: bold 13.5pt Helvetica, Arial, sans-serif; margin: 15pt 0 6pt; break-after: avoid; }
h3    { font: bold 11.5pt Helvetica, Arial, sans-serif; margin: 10pt 0 4pt; break-after: avoid; }
p, ul, ol { margin: 0 0 7pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt; font-size: 9.5pt; break-inside: avoid; }
th    { border-bottom: 1.2pt solid #111; text-align: left; padding: 3pt 5pt; }
td    { border-bottom: 0.5pt solid #bbb; padding: 3pt 5pt; }
img   { display: block; max-width: 100%; max-height: 68mm; margin: 6pt auto 2pt; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 4pt; break-inside: avoid; }
.grid img { margin: 0; width: 100%; }
p:has(img) { break-inside: avoid; }
em    { color: #333; }
code, pre { font: 9pt Menlo, monospace; }
pre   { background: #f2f3f4; padding: 6pt 8pt; break-inside: avoid; }
hr    { display: none; }
"""


def print_pdf(page: Path, profile: Path):
    """Chrome sometimes stays running after printing, so stop it once the file is complete."""
    OUTPUT.unlink(missing_ok=True)
    chrome = subprocess.Popen(
        [CHROME, "--headless", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}",
         "--no-pdf-header-footer", "--allow-file-access-from-files",
         f"--print-to-pdf={OUTPUT.resolve()}", page.as_uri()],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline, last_size = time.time() + 90, -1
        while time.time() < deadline:
            time.sleep(1)
            size = OUTPUT.stat().st_size if OUTPUT.exists() else -1
            if size > 0 and (size == last_size or chrome.poll() is not None):
                return
            last_size = size
        raise SystemExit("Chrome did not produce the PDF within 90 seconds.")
    finally:
        chrome.kill()
        chrome.wait()


def main():
    body = markdown.markdown(SOURCE.read_text(), extensions=["tables", "fenced_code"])
    base = SOURCE.parent.resolve().as_uri() + "/"
    html = (f'<!doctype html><meta charset="utf-8"><base href="{base}">'
            f"<title>DefectAI report</title><style>{STYLE}</style><body>{body}</body>")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(html)
        print_pdf(page, Path(tmp) / "profile")
    print(f"Wrote {OUTPUT} ({len(PdfReader(OUTPUT).pages)} pages)")


if __name__ == "__main__":
    main()
