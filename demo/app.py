"""
demo/app.py
Gradio demo for DefectAI surface defect detection.

Usage:
    python demo/app.py                      # uses best available model
    python demo/app.py --weights models/M3/weights/best.pt
"""

import argparse
import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CLASS_COLORS = [
    (255,  60,  60),
    ( 60, 180, 255),
    ( 60, 255,  60),
    (255, 180,  60),
    (180,  60, 255),
    (255, 255,  60),
]

DEFAULT_WEIGHTS = "models/M3/weights/best.pt"
FALLBACK_WEIGHTS = [
    "models/M2/weights/best.pt",
    "models/M1/weights/best.pt",
    "yolo11n.pt",
]


def find_weights(requested: str) -> str:
    if Path(requested).exists():
        return requested
    for w in FALLBACK_WEIGHTS:
        if Path(w).exists():
            print(f"[INFO] {requested} not found, using {w}")
            return w
    return "yolo11n.pt"


def load_model(weights: str) -> YOLO:
    return YOLO(weights)


def predict(model: YOLO, image: np.ndarray, conf_threshold: float):
    """Run inference and return annotated image + summary text."""
    # Convert RGB (Gradio default) to BGR for OpenCV
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    results = model.predict(img_bgr, conf=conf_threshold, verbose=False)[0]

    annotated = img_bgr.copy()
    detections = []

    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_idx = int(box.cls[0])
            conf    = float(box.conf[0])
            name    = CLASS_NAMES[cls_idx] if cls_idx < len(CLASS_NAMES) else f"class_{cls_idx}"
            color   = CLASS_COLORS[cls_idx % len(CLASS_COLORS)]

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{name} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            detections.append((name, conf))

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    if detections:
        counts = {}
        for name, _ in detections:
            counts[name] = counts.get(name, 0) + 1
        summary_lines = [f"**{len(detections)} defect(s) detected:**"]
        for name, cnt in sorted(counts.items()):
            confs = [c for n, c in detections if n == name]
            summary_lines.append(f"- {name}: {cnt} (avg conf {np.mean(confs):.2f})")
        summary = "\n".join(summary_lines)
    else:
        summary = "No defects detected above confidence threshold."

    return annotated_rgb, summary


def build_interface(model: YOLO) -> gr.Blocks:
    with gr.Blocks(title="DefectAI – Steel Surface Defect Detector") as demo:
        gr.Markdown(
            """# DefectAI – Industrial Surface Defect Detection
            Upload a metal surface image to detect defects.
            Detects: **crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches**
            > *This is a course project prototype, not a certified inspection system.*
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp_image = gr.Image(type="numpy", label="Input Image")
                conf_slider = gr.Slider(
                    minimum=0.1, maximum=0.95, value=0.25, step=0.05,
                    label="Confidence Threshold"
                )
                run_btn = gr.Button("Detect Defects", variant="primary")
            with gr.Column(scale=1):
                out_image   = gr.Image(type="numpy", label="Detected Defects")
                out_summary = gr.Markdown(label="Summary")

        # One test-split image per class, tracked in git so a fresh clone has examples too.
        gr.Examples(
            examples=[[str(p)] for p in sorted(Path("mobile/assets/samples").glob("*.jpg"))],
            inputs=inp_image,
        )

        run_btn.click(
            fn=lambda img, conf: predict(model, img, conf),
            inputs=[inp_image, conf_slider],
            outputs=[out_image, out_summary],
        )

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--port",    default=7860, type=int)
    parser.add_argument("--share",   action="store_true")
    args = parser.parse_args()

    weights = find_weights(args.weights)
    print(f"[INFO] Loading model from {weights}")
    model = load_model(weights)

    demo = build_interface(model)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
