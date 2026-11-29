"""
api/server.py  –  DefectAI FastAPI inference server

Run:
    source .venv/bin/activate
    python api/server.py

Then open http://localhost:8000/docs to test via browser.
Phone and laptop must be on the same WiFi network.
Find your laptop's local IP with:  ipconfig getifaddr en0  (Mac)
"""

import io
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]

WEIGHTS_PRIORITY = [
    "models/M3/weights/best.pt",
    "models/M2/weights/best.pt",
    "models/M1/weights/best.pt",
    "yolo11n.pt",
]


def find_weights() -> str:
    for w in WEIGHTS_PRIORITY:
        if Path(w).exists():
            return w
    raise FileNotFoundError("No model weights found. Run training first.")


app = FastAPI(
    title="DefectAI Inference API",
    description="Steel surface defect detection using YOLO11",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model once at startup
_weights = find_weights()
print(f"[INFO] Loading model: {_weights}")
model = YOLO(_weights)
print(f"[INFO] Model ready. Starting server …")


@app.get("/health")
def health():
    return {"status": "ok", "model": _weights}


@app.post("/detect")
async def detect(
    file: UploadFile = File(..., description="JPEG/PNG image from phone camera"),
    conf: float = Query(0.25, ge=0.05, le=0.95, description="Confidence threshold"),
):
    """
    Run defect detection on an uploaded image.

    Returns normalised bounding boxes (0–1) so the mobile app can scale
    them to any screen size without knowing the original pixel dimensions.
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse(status_code=400, content={"error": "Could not decode image"})

    h, w = img.shape[:2]
    results = model.predict(img, conf=conf, verbose=False)[0]

    detections = []
    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_idx = int(box.cls[0])
            detections.append({
                "class":      CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else f"class_{cls_idx}",
                "confidence": round(float(box.conf[0]), 3),
                "bbox": {          # normalised 0-1
                    "x1": round(x1 / w, 4),
                    "y1": round(y1 / h, 4),
                    "x2": round(x2 / w, 4),
                    "y2": round(y2 / h, 4),
                },
            })

    # Sort by confidence descending
    detections.sort(key=lambda d: d["confidence"], reverse=True)

    return {
        "detections": detections,
        "count":      len(detections),
        "model":      Path(_weights).parts[-3] if len(Path(_weights).parts) >= 3 else _weights,
        "image_size": {"width": w, "height": h},
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
