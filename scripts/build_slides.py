"""
build_slides.py
Builds report/DefectAI_slides.pptx (10-minute talk) from the result files, so the
charts and numbers follow results/ after a re-evaluation. The written takeaways
are fixed text and must be re-checked if the numbers change.

Usage:
    python scripts/build_slides.py
"""

import csv
from collections import Counter
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

OUTPUT = Path("report/DefectAI_slides.pptx")
SAMPLES = Path("mobile/assets/samples")
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
LABELS = ["Crazing", "Inclusion", "Patches", "Pitted surface", "Rolled-in scale", "Scratches"]
MODELS = ["M1", "M2", "M3"]

INK = RGBColor(0x16, 0x21, 0x2C)
MUTED = RGBColor(0x54, 0x62, 0x70)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xEE, 0xF1, 0xF3)
SERIES = {"M1": RGBColor(0x9A, 0xA7, 0xB4), "M2": RGBColor(0xD9, 0x82, 0x2B), "M3": RGBColor(0x1D, 0x4E, 0x9E)}

metrics = {m: pd.read_csv(f"results/metrics/{m}_metrics.csv").set_index("split") for m in MODELS}
errors = list(csv.DictReader(open("results/error_analysis/M3/error_log.csv")))

deck = Presentation()
deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)


def text(slide, x, y, w, h, lines, size=18, colour=INK, bold=False, align=PP_ALIGN.LEFT, gap=8):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = Emu(0)
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment, p.space_after = align, Pt(gap)
        run = p.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.name = Pt(size), bold, "Calibri"
        run.font.color.rgb = colour
    return box


def new_slide(title, notes, dark=False):
    slide = deck.slides.add_slide(deck.slide_layouts[5])  # title only
    if dark:
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = INK
    holder = slide.shapes.title
    holder.left, holder.top, holder.width, holder.height = Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9)
    holder.text = title
    p = holder.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.runs[0].font.size, p.runs[0].font.bold, p.runs[0].font.name = Pt(34), True, "Calibri"
    p.runs[0].font.color.rgb = WHITE if dark else INK
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def chart(slide, x, y, w, h, categories, series, kind=XL_CHART_TYPE.COLUMN_CLUSTERED,
          title=None, labels=False, top=1.0, legend=True, size=13):
    data = CategoryChartData()
    data.categories = categories
    for name, values in series.items():
        data.add_series(name, [round(float(v), 3) for v in values])
    graphic = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
    graphic.font.size, graphic.font.name = Pt(size), "Calibri"
    graphic.font.color.rgb = INK
    graphic.has_title = bool(title)
    if title:
        graphic.chart_title.text_frame.text = title
        run = graphic.chart_title.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold = Pt(size + 2), True
    graphic.has_legend = legend
    if legend:
        graphic.legend.position, graphic.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    if top is not None:
        graphic.value_axis.minimum_scale, graphic.value_axis.maximum_scale = 0, top
    graphic.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xD5, 0xDC, 0xE2)
    for name, plotted in zip(series, graphic.plots[0].series):
        colour = SERIES.get(name, SERIES["M3"])
        if kind == XL_CHART_TYPE.LINE_MARKERS:
            plotted.format.line.color.rgb = colour
            plotted.marker.format.fill.solid()
            plotted.marker.format.fill.fore_color.rgb = colour
            plotted.smooth = False
        else:
            plotted.format.fill.solid()
            plotted.format.fill.fore_color.rgb = colour
    if labels:
        plot = graphic.plots[0]
        plot.has_data_labels = True
        plot.data_labels.number_format, plot.data_labels.number_format_is_linked = "0.000" if top == 1.0 else "0", False
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        plot.data_labels.font.size = Pt(size)
    return graphic


clean = {m: metrics[m].loc["test"] for m in MODELS}
degraded_mean = {m: metrics[m].drop("test").mAP50.mean() for m in MODELS}

# 1. Title
s = new_slide("DefectAI", "Introduce the team and the one-line question: how well can we find steel "
              "defects, and how quickly does that break when the image gets worse?", dark=True)
text(s, 0.6, 1.5, 12, 0.6, "Finding defects on rolled steel, and measuring where detection breaks", 24, WHITE)
text(s, 0.6, 2.3, 12, 0.5, "Mustafa Hussain Khan, Syed Attique, Moiz", 18, PALE)
for i, name in enumerate(CLASSES):
    s.shapes.add_picture(str(SAMPLES / f"{name}.jpg"), Inches(0.6 + i * 2.05), Inches(4.3), Inches(1.88))
    text(s, 0.6 + i * 2.05, 6.3, 1.88, 0.4, LABELS[i], 14, PALE)

# 2. Problem
s = new_slide("Six defect types, two questions", "Manual inspection tires and disagrees. The tool "
              "is a second pair of eyes; the inspector decides. Point out that crazing and rolled-in "
              "scale are textures, the others have clearer outlines.")
text(s, 0.6, 1.7, 5.6, 4.5, [
    "Surface defects on steel are often still found by eye.",
    "1.  How accurately can a small fine-tuned detector find six defect types?",
    "2.  How much accuracy is lost under darkness, blur, noise and compression, and does stronger augmentation recover it?",
    "Output is advice for an inspector, not a pass/fail decision.",
], 20, gap=18)
for i, name in enumerate(CLASSES):
    x, y = 6.8 + (i % 3) * 2.05, 1.6 + (i // 3) * 2.5
    s.shapes.add_picture(str(SAMPLES / f"{name}.jpg"), Inches(x), Inches(y), Inches(1.85))
    text(s, x, y + 1.92, 1.85, 0.35, LABELS[i], 14)

# 3. Data and models
s = new_slide("Data and models", "NEU-DET: 1,800 grayscale images, 200 pixels square. Stratified "
              "70/15/15 split, seed 42. M3 started from M2, the better model on validation, and trained "
              "on random darkening, blur, noise and JPEG. It also had more training than M1 or M2.")
for i, (value, caption) in enumerate([("1,260", "training images"), ("270", "validation images"),
                                      ("270", "held-out test images"), ("12", "degraded test copies")]):
    text(s, 0.6 + i * 3.1, 1.6, 2.8, 0.9, value, 52, SERIES["M3"], True)
    text(s, 0.6 + i * 3.1, 2.55, 2.8, 0.4, caption, 16, MUTED)
rows = [("Model", "What it is", "Epochs"),
        ("B0", "YOLO11n with COCO weights only, no defect classes", "none"),
        ("M1", "YOLO11n fine-tuned on NEU-DET", "100"),
        ("M2", "YOLO11s (larger) fine-tuned on NEU-DET", "100"),
        ("M3", "M2 trained further with darkening, blur, noise and JPEG augmentation", "99 more")]
table = s.shapes.add_table(len(rows), 3, Inches(0.6), Inches(3.5), Inches(12.1), Inches(2.8)).table
for c, width in enumerate((1.3, 9.0, 1.8)):
    table.columns[c].width = Inches(width)
for r, row in enumerate(rows):
    for c, value in enumerate(row):
        cell = table.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = INK if r == 0 else (PALE if r % 2 else WHITE)
        cell.text = value
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold = Pt(17), r == 0
        run.font.color.rgb = WHITE if r == 0 else INK

# 4. Clean results
s = new_slide("On clean images the three models are close",
              "B0 scores near zero because its classes are COCO's, by construction. M3 gives up about two "
              "points against M2 on clean images. With 270 images and one run each, we do not claim a "
              "winner from gaps this small.")
chart(s, 0.6, 1.5, 8.4, 5.4, ["mAP@0.5", "mAP@0.5:0.95"],
      {m: [clean[m].mAP50, clean[m].mAP50_95] for m in MODELS}, labels=True)
text(s, 9.5, 1.9, 3.3, 4.5, [
    f"M3 is slightly lower on clean images ({clean['M3'].mAP50:.3f} against {clean['M2'].mAP50:.3f} for M2).",
    "The larger YOLO11s showed no clear advantage.",
    "Gaps this small are within what one run on 270 images can resolve.",
], 18, gap=18)

# 5. Per class
s = new_slide("Crazing and rolled-in scale are hardest",
              "Both are diffuse textures with no sharp outline, so a bounding box is a poor description. "
              "Compared with M2, M3 loses most on pitted surface and crazing.")
chart(s, 0.6, 1.5, 12.1, 5.4, LABELS,
      {m: [clean[m][f"mAP50_{c}"] for c in CLASSES] for m in MODELS}, title="Test mAP@0.5 by class")

# 6. Robustness curves
s = new_slide("M1 and M2 break under corruption; M3 holds up far better",
              "L1 to L3 is mild to severe. L3 is deliberately harsh. Without corruption training, noise "
              "and darkness are worst: M1 and M2 fall below 0.11. Darkness is still M3's weakest case.")
for i, (kind, name) in enumerate([("brightness", "Darkening"), ("blur", "Blur"),
                                  ("noise", "Noise"), ("jpeg", "JPEG compression")]):
    chart(s, 0.5 + (i % 2) * 6.2, 1.35 + (i // 2) * 3.0, 6.0, 2.95, ["Clean", "L1", "L2", "L3"],
          {m: [clean[m].mAP50] + [metrics[m].loc[f"{kind}_L{l}"].mAP50 for l in (1, 2, 3)] for m in MODELS},
          XL_CHART_TYPE.LINE_MARKERS, title=name, legend=i >= 2, size=11)

# 7. What M3 gained
early = pd.read_csv("results/metrics/M3_early_metrics.csv").set_index("split")
early_mean = early.drop("test").mAP50.mean()
s = new_slide("Training on corruptions recovers much of the loss",
              "M3 beats every other model on all 12 degraded sets. Control evidence: an earlier run with "
              "extra training but no corruption gained far less. It is not a strict control, and the test "
              "corruptions are the same four families used in training.")
gains = chart(s, 0.6, 1.5, 8.2, 5.4, ["Clean", "Average of 12", "Dark L3", "Blur L3", "Noise L3", "JPEG L3"],
              {m: [clean[m].mAP50, degraded_mean[m]] +
                  [metrics[m].loc[f"{k}_L3"].mAP50 for k in ("brightness", "blur", "noise", "jpeg")]
               for m in ("M2", "M3")}, labels=True, size=12)
gains.plots[0].gap_width = 60  # wider bars keep neighbouring value labels apart
text(s, 9.3, 1.8, 3.5, 4.8, [
    f"Degraded average rises from {degraded_mean['M2']:.3f} (M2) to {degraded_mean['M3']:.3f} (M3).",
    f"Extra training without corruption: {degraded_mean['M1']:.3f} to {early_mean:.3f}.",
    "Strong darkening is still hard.",
    "Shown only for simulated faults of the kinds used in training.",
], 18, gap=16)

# 8. Errors
tags = Counter(e["tag"] for e in errors)
found = 634 - sum(n for t, n in tags.items() if t.startswith("fn_"))
s = new_slide("Box extent is the main error, not wrong labels",
              f"M3 at confidence 0.25 finds {found} of 634 annotated defects. A 'poor box' overlaps a "
              "defect but with IoU below 0.5. No well-placed box had the wrong class.")
groups = {"Poor box": ("fp_poor_box", "fn_poor_box"), "Background alarm": ("fp_background",),
          "Missed": ("fn_missed", "fn_low_contrast"), "Missed, small": ("fn_small",),
          "Duplicate": ("fp_duplicate",), "Wrong class": ("fp_wrong_class", "fn_wrong_class")}
groups = {name: names for name, names in groups.items() if sum(tags[t] for t in names)}
counts = [sum(tags[t] for t in names) for names in groups.values()]
chart(s, 0.5, 1.4, 5.6, 5.5, list(groups), {"Errors": counts}, XL_CHART_TYPE.COLUMN_CLUSTERED,
      labels=True, top=max(counts) * 1.15, legend=False, size=12,
      title="False positives and false negatives")
s.shapes.add_picture("results/error_analysis/M3/examples_errors.png", Inches(6.4), Inches(1.55), Inches(6.4))

# 9. Demo
s = new_slide("Live demo: phone to model",
              "Show the phone app: take a photo or upload a test image saved on the phone. The laptop runs "
              "the model. Keep a few test images ready as a backup. Say that accuracy on camera photos "
              "has not been measured. The screenshots show the web build of the app with M3 on one "
              "test image.")
text(s, 0.6, 1.8, 6.2, 4.5, [
    "Take a photo or upload an image on the phone.",
    "A FastAPI server on the laptop runs M3 and returns boxes, classes and confidence.",
    "A Gradio web app offers the same detection in the browser.",
    "Trained only on close-up grayscale steel images: other surfaces and photos of screens are unreliable.",
], 20, gap=18)
for i, shot in enumerate(["report/figures/app_home.jpg", "report/figures/app_result.jpg"]):
    s.shapes.add_picture(shot, Inches(7.3 + i * 2.8), Inches(1.4), height=Inches(5.6))

# 10. Close
s = new_slide("What we learned, and what is still open",
              "Close with honesty about scope. Mention that an audit found our first evaluation used a "
              "different split from training; all numbers shown are from the corrected evaluation.",
              dark=True)
for i, (head, lines) in enumerate([
    ("Shown", ["About 0.74 to 0.77 mAP@0.5 on unseen benchmark images.",
               "Strong corruption removes most of it from M1 and M2.",
               "Training on those corruptions recovers much of the loss."]),
    ("Not shown", ["Performance on our own or other real-world photos.",
                   "Robustness to other or combined faults.",
                   "Variation between training runs."]),
    ("Next", ["Control run: more training without corruption.",
              "Collect and label our own images.",
              "Clearer annotation rules for crazing and scale."]),
]):
    text(s, 0.6 + i * 4.15, 1.9, 3.7, 0.5, head, 24, WHITE, True)
    text(s, 0.6 + i * 4.15, 2.7, 3.7, 4.0, lines, 18, PALE, gap=16)

deck.save(OUTPUT)
print(f"Wrote {OUTPUT} ({len(deck.slides)} slides)")
