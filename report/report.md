# DefectAI: Steel Surface Defect Detection with YOLO11 and a Robustness Evaluation

Course project report, November 2026

Mustafa Hussain Khan, Syed Attique, Moiz

## Abstract

We fine-tune YOLO11 to detect six types of defect on hot-rolled steel (NEU-DET) and measure how much accuracy is lost when the test images are darkened, blurred, made noisy or JPEG-compressed. Three fine-tuned models are compared with a COCO-pretrained baseline: YOLO11n (M1), YOLO11s (M2) and a further-trained YOLO11n with stronger augmentation (M3). On 270 held-out test images M3 reaches mAP@0.5 of 0.778, against 0.766 for M1 and 0.755 for M2, but it has the lowest mAP@0.5:0.95 of the three. Every model degrades severely: at the strongest level of each corruption, mAP@0.5 falls by 54% to 95%. M3 has the highest average over the twelve degraded test sets (0.426, against 0.392 for M1 and 0.359 for M2), with its clearest gain under JPEG compression. Because M3 differs from M1 and M2 in several ways at once, and its augmentation did not include blur, noise or compression, we cannot say what caused that gain. Most detection errors at confidence 0.25 are boxes that cover the right area with the wrong extent, rather than wrong class labels.

## 1. Problem definition

Surface defects on rolled steel are often still found by people looking at the metal. Inspectors tire, disagree and miss faint defects, while automated inspection lines are expensive. We train a detector that returns a class label, bounding box and confidence score for each defect. The intended use is a second pair of eyes: the tool marks suspect regions and an inspector decides. It is a course project and not a certified inspection system.

A high score on a benchmark's own test split says little about behaviour on images taken in worse conditions. We therefore ask two questions:

1. How accurately can a small pretrained detector, fine-tuned on NEU-DET, find the six defect types?
2. How much accuracy is lost under darkness, blur, noise and compression, and does stronger training augmentation recover any of it?

## 2. Dataset

### 2.1 Source and classes

NEU-DET contains 1,800 grayscale images of hot-rolled steel strip at 200 x 200 pixels, 300 per class, with bounding-box annotations [1, 2]. We downloaded the Kaggle copy `kaustubhdikshit/neu-surface-defect-database`.

| Class | Description |
|---|---|
| crazing | Fine network of surface cracks |
| inclusion | Embedded foreign material |
| patches | Irregular patches of different texture |
| pitted_surface | Small pits or cavities |
| rolled-in_scale | Oxide scale pressed into the surface during rolling |
| scratches | Linear surface damage |

### 2.2 Licence and approval

We found no explicit licence text for this dataset. The IEEE DataPort listing (DOI 10.21227/j84r-f770) states none and requires a login to download. We use the data only for this coursework and do not redistribute it as a whole; a few images appear in the figures and in the demo app. **Instructor approval: [team to confirm].**

### 2.3 Preparation and split

`scripts/prepare_dataset.py` converts the Pascal VOC XML annotations to YOLO format and splits the images 70/15/15, stratified by class, with seed 42. Each image appears in exactly one split by file name. The source data contains one pair of identical images under different names, which fall in the training and validation splits; the test split shares no image content with either.

| Split | Images | Images per class | Annotated boxes |
|---|---|---|---|
| Train | 1,260 | 210 | 2,913 |
| Validation | 270 | 45 | 641 |
| Test | 270 | 45 | 635 |

| Boxes per class | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|
| Train | 491 | 691 | 606 | 293 | 438 | 394 |
| Validation | 101 | 163 | 140 | 71 | 86 | 80 |
| Test | 97 | 157 | 135 | 68 | 104 | 74 |

Boxes are unevenly distributed: inclusion has more than twice as many training boxes as pitted_surface. One test annotation file repeats a box; Ultralytics and our error analysis count it once, giving 634 test boxes.

### 2.4 Degraded test sets

`scripts/generate_degradations.py` creates twelve altered copies of the test split at the original resolution. Labels are unchanged.

| Degradation | Parameter | L1 | L2 | L3 |
|---|---|---|---|---|
| Brightness | gamma darkening | 0.40 | 0.25 | 0.10 |
| Blur | Gaussian sigma (pixels) | 1 | 3 | 5 |
| Noise | Gaussian standard deviation (grey levels) | 10 | 25 | 50 |
| JPEG | quality | 50 | 25 | 10 |

The L3 settings are deliberately harsh. A blur of 5 pixels or noise of 50 grey levels on a 200-pixel image removes much of the texture that defines several classes.

## 3. Method

### 3.1 Models

| ID | Architecture | Parameters | Starting weights | Epochs run (best) |
|---|---|---|---|---|
| B0 | YOLO11n | 2.6 M | COCO | none |
| M1 | YOLO11n | 2.6 M | COCO | 100 (79) |
| M2 | YOLO11s | 9.4 M | COCO | 100 (93) |
| M3 | YOLO11n | 2.6 M | M1 best weights | 94 (74) |

B0 keeps the 80-class COCO output layer, whose class indices have no relation to our six classes. Its near-zero score is expected by construction and only confirms that the pretrained model cannot be used directly. It does not measure how well pretrained features transfer.

### 3.2 Training configuration

Models were trained on a Google Colab T4 GPU with Ultralytics 8.4.220 [3, 4] at image size 640, batch size 16, early-stopping patience 20, the AdamW optimiser with initial learning rate 0.001, a linear schedule ending at 1% of that rate, three warm-up epochs and mosaic augmentation switched off for the last ten epochs. All values below were read from the saved model files.

| Augmentation | M1 and M2 | M3 |
|---|---|---|
| hsv_h / hsv_s / hsv_v | 0.015 / 0.7 / 0.4 | 0.015 / 0.3 / 0.6 |
| Rotation (degrees) | 0 | 5 |
| Translate / scale | 0.1 / 0.5 | 0.05 / 0.3 |
| Horizontal flip | 0.5 | 0.5 |
| Mosaic / mixup | 1.0 / 0.0 | 0.5 / 0.1 |
| Random erasing / copy-paste | 0.4 / 0.0 | 0.3 / 0.1 |

Ultralytics applies random erasing to classification only, and copy-paste needs segmentation masks, so neither is expected to affect these detection runs.

### 3.3 Departures from the proposal

- **M3 augmentation.** The proposal specified training on the same blur, darkness, noise and compression used in testing. The evaluated M3 only varies brightness and saturation more strongly, alongside geometric and mixing changes. It contains no blur, noise or compression.
- **Choice of M3's starting weights.** The notebook compared M1 and M2 on the test split (0.766 against 0.755) and chose M1. The proposal required validation data, which favoured M2 (0.759 against 0.721). M3 results therefore carry a small selection bias.
- **Extra training.** M3 continues from M1, so it has had roughly twice as many epochs as M1 or M2.
- **Own photographs.** The planned set of about 150 own images, its labelling guide and the label agreement check were not completed because of time.

`scripts/train.py` now implements the intended M3 (validation-based choice, corruption augmentation applied at native resolution with Albumentations [5]). Its results are not part of this report.

### 3.4 Evaluation

We report precision, recall, mAP@0.5 and mAP@0.5:0.95 using Ultralytics validation. Precision and recall are taken at the confidence that maximises F1. Confusion matrices and the error analysis use a fixed confidence of 0.25.

An earlier version of our evaluation used a different split script from the training notebook. As a result 149 images in that test set had been used for training, and the scores were too high. All results here use the training split: rebuilding it locally reproduces the validation scores stored in the three model files to within 0.005 mAP@0.5.

## 4. Results

### 4.1 Clean data

| Model | Val mAP@0.5 | Test precision | Test recall | Test mAP@0.5 | Test mAP@0.5:0.95 |
|---|---|---|---|---|---|
| B0 | not measured | 0.184 | 0.006 | 0.004 | 0.002 |
| M1 | 0.721 | 0.774 | 0.688 | 0.766 | **0.437** |
| M2 | **0.759** | 0.774 | 0.701 | 0.755 | 0.430 |
| M3 | 0.742 | 0.737 | **0.718** | **0.778** | 0.410 |

![Overall scores on the clean test split](../results/plots/model_comparison.png)

The three fine-tuned models are close. The ranking changes between validation and test and between the two mAP measures. With 270 images per split and one training run per model, we do not treat gaps of one or two points as meaningful. The larger YOLO11s showed no clear advantage over YOLO11n on this small dataset. M3 trades tighter localisation (lower mAP@0.5:0.95) for slightly higher recall.

### 4.2 Per-class results

| Test mAP@0.5 | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|
| M1 | 0.465 | 0.823 | 0.910 | 0.821 | 0.650 | 0.926 |
| M2 | 0.429 | 0.836 | 0.895 | 0.855 | 0.595 | 0.921 |
| M3 | 0.544 | 0.803 | 0.894 | 0.821 | 0.697 | 0.909 |

![Per-class mAP@0.5 on the clean test split](../results/plots/per_class_map50.png)

Scratches and patches are the easiest classes. Crazing is the hardest, followed by rolled-in scale. Both are textures spread over a region, with no sharp outline to place a box around. M3's overall lead comes mainly from these two classes.

![M3 confusion matrix at confidence 0.25](../results/confusion_matrices/M3/confusion_matrix.png)

*Figure: M3 confusion matrix. Confusion between defect classes is rare. Most mistakes are between a defect and background.*

![M3 precision-recall curves](../results/confusion_matrices/M3/BoxPR_curve.png)

*Figure: M3 precision-recall curves on the clean test split.*

### 4.3 Robustness

| Test set (mAP@0.5) | M1 | M2 | M3 |
|---|---|---|---|
| Clean | 0.766 | 0.755 | **0.778** |
| Brightness L1 | **0.674** | 0.623 | 0.659 |
| Brightness L2 | 0.444 | 0.400 | **0.462** |
| Brightness L3 | 0.108 | 0.092 | **0.127** |
| Blur L1 | **0.614** | 0.586 | 0.585 |
| Blur L2 | 0.323 | 0.282 | **0.338** |
| Blur L3 | 0.248 | 0.204 | **0.274** |
| Noise L1 | 0.572 | 0.555 | **0.638** |
| Noise L2 | 0.249 | 0.249 | **0.294** |
| Noise L3 | 0.069 | **0.089** | 0.036 |
| JPEG L1 | 0.719 | 0.696 | **0.728** |
| JPEG L2 | 0.523 | 0.464 | **0.621** |
| JPEG L3 | 0.160 | 0.067 | **0.356** |
| Mean of the 12 degraded sets | 0.392 | 0.359 | **0.426** |

| Loss at L3, relative to clean | M1 | M2 | M3 |
|---|---|---|---|
| Brightness | 85.9% | 87.9% | **83.7%** |
| Blur | 67.7% | 73.0% | **64.8%** |
| Noise | 90.9% | **88.2%** | 95.3% |
| JPEG | 79.2% | 91.1% | **54.2%** |

<div class="grid">
<img src="../results/plots/robustness_brightness.png" alt="Brightness">
<img src="../results/plots/robustness_blur.png" alt="Blur">
<img src="../results/plots/robustness_noise.png" alt="Noise">
<img src="../results/plots/robustness_jpeg.png" alt="JPEG compression">
</div>

**What the tests show.**

- Accuracy is lost quickly. Even the mildest level costs between 5 and 20 points of mAP@0.5, and L2 blur or noise leaves every model below 0.35.
- Strong noise and strong darkening are the most damaging: at L3 every model is below 0.13.
- M3 scores above M1 on 9 of the 12 degraded sets. M1 is better under mild darkening, mild blur and the strongest noise.
- The largest difference is JPEG at L3 (0.356 for M3, 0.160 for M1, 0.067 for M2).
- M2, the larger model, has the lowest average under degradation.
- The classes fail differently. All three models score 0.000 on crazing at blur L3, while scratches and patches keep more of their accuracy under blur and compression.

**What they do not show.** M3 was not trained on blur, noise or compression, and it differs from M1 in augmentation settings and total training time. Its advantage cannot be attributed to any one of these. The answer to whether matching augmentation recovers the lost accuracy remains open until the corrected M3 is trained.

## 5. Error analysis

`scripts/error_analysis.py` matches M3's test predictions (confidence 0.25) one-to-one with annotations of the same class at IoU of at least 0.5. Of 634 annotated defects, 440 are found. There are 195 false positives and 194 false negatives.

| Tag | Meaning | Count |
|---|---|---|
| fp_poor_box | Overlaps a defect (IoU 0.1 to 0.5) but not enough to match | 131 |
| fp_background | Overlaps no defect (IoU below 0.1) | 59 |
| fp_duplicate | Second box on an already matched defect | 4 |
| fp_wrong_class | Well placed but wrong label | 1 |
| fn_poor_box | Defect has an overlapping prediction that does not match | 111 |
| fn_missed | No overlapping prediction, normal size and contrast | 37 |
| fn_small | No overlapping prediction, box under 5% of the image | 35 |
| fn_low_contrast | No overlapping prediction, grey-level deviation under 15 | 10 |
| fn_wrong_class | Found, but given another label | 1 |

| Count by class | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|
| False positives | 55 | 46 | 19 | 14 | 35 | 26 |
| False negatives | 59 | 47 | 24 | 14 | 40 | 10 |

![Correct detections](../results/error_analysis/M3/examples_correct.png)

![Images with errors](../results/error_analysis/M3/examples_errors.png)

*Figure: the first fully correct image and the first image with errors for each class, in file order.*

**Findings.**

- **Box extent is the main problem.** Poor boxes make up 67% of false positives and 57% of false negatives. The model often finds the right region but splits it, merges it or draws a different extent, as in the crazing and rolled-in scale examples. For diffuse defects the annotated extent is itself a judgement call.
- **Class labels are reliable.** Only one well-placed box carried the wrong class.
- **Crazing accounts for the most misses**: 59 of its 97 annotated defects are not matched.
- **Small inclusions are missed.** 26 of the 35 small-defect misses are inclusions.
- **Background alarms** make up 30% of false positives, most often reported as inclusion.
- **Duplicates are rare** (4), so changing the non-maximum suppression threshold would not help much.

Possible next steps, none of which we have tested, are higher input resolution for narrow inclusions, clearer annotation rules for diffuse classes, and a confidence threshold chosen per class on validation data.

## 6. Demonstration

- **Gradio web app** (`demo/app.py`): upload an image and see boxes, class names, confidence scores and a defect count.
- **Phone app** (`mobile/`, React Native with Expo): take a photo or upload one; a FastAPI server (`api/server.py`) on a laptop runs M3 and returns the boxes.

The phone app has been run on a real phone. Its accuracy on camera photos has not been measured. The model saw only close-up grayscale NEU-DET images, so results on other surfaces, or on photos of a screen, should not be trusted.

## 7. Limitations

- All data comes from one source with controlled imaging. We have no evidence about other mills, cameras or metals.
- Own photographs were not collected, so the gap between benchmark and real-world images, a central aim of the proposal, was not measured.
- Degradations are simulated, applied one at a time and may not resemble real camera faults.
- One training run per model and 270 test images give no estimate of variation between runs.
- The test split was evaluated more than once, including to choose M3's starting weights and again after correcting the evaluation split.
- Crazing and rolled-in scale detection is too weak to rely on.

## 8. Ethics and responsible use

- **Intended role.** Output is advisory. A missed defect can pass faulty material and a false alarm can scrap good material, so a qualified person must make the decision.
- **Over-trust.** Confidence scores are not calibrated probabilities. Showing boxes can encourage inspectors to look only where the tool points.
- **Operating conditions.** Our robustness results show sharp failure in poor lighting and noisy images. The tool should not be used without checking image quality.
- **Privacy.** The dataset shows only steel surfaces. We collected no photographs of people or private places. The phone app sends images only to the server address entered in the app, over an unencrypted local connection, and the server code does not save them.
- **Licensing.** The dataset licence is unconfirmed (section 2.2). Ultralytics YOLO11 is distributed under AGPL-3.0, which would apply to any redistribution or networked product built from this work.

## 9. AI-use disclosure

| Date | Tool | Used for |
|---|---|---|
| 28 Nov 2026 | Claude Code | Project scaffold, data, training and evaluation scripts, Colab notebook |
| 29 Nov 2026 | Claude Code | Robustness runs, plots, first error analysis and report draft, API server and phone app |
| 29 Nov 2026 | Claude Code | Audit that found the mismatched evaluation split and errors in the first report; corrected scripts, reran evaluation, rewrote this report and prepared slides |

The audit matters here: earlier AI-generated scripts and text contained errors that changed the reported results. **Team review of code and text: [team to confirm what each member checked].**

## 10. Contributions

**[Team to confirm. List only work each member actually did.]**

| Member | Contribution |
|---|---|
| Mustafa Hussain Khan | [to confirm] |
| Syed Attique | [to confirm] |
| Moiz | [to confirm] |

## References

1. K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, vol. 285, pp. 858-864, 2013.
2. Y. He, K. Song, Q. Meng and Y. Yan, "An end-to-end steel surface defect detection approach via fusing multiple hierarchical features," *IEEE Transactions on Instrumentation and Measurement*, 2020.
3. G. Jocher and J. Qiu, Ultralytics YOLO11, 2024. https://github.com/ultralytics/ultralytics
4. R. Khanam and M. Hussain, "YOLOv11: An overview of the key architectural enhancements," arXiv:2410.17725, 2024.
5. A. Buslaev et al., "Albumentations: Fast and flexible image augmentations," *Information*, vol. 11, no. 2, 2020.

## Appendix: reproducing the results

```bash
python scripts/prepare_dataset.py
python scripts/generate_degradations.py
python scripts/evaluate.py --model all
python scripts/confusion_and_curves.py --model all
python scripts/analyze_results.py
python scripts/error_analysis.py --model M3
python scripts/build_report.py
```
