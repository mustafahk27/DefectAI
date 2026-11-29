# DefectAI: Steel Surface Defect Detection with YOLO11 and a Robustness Evaluation

Course project report, November 2026

Mustafa Hussain Khan, Syed Attique, Moiz

## Abstract

We fine-tune YOLO11 to detect six types of defect on hot-rolled steel (NEU-DET) and measure how much accuracy is lost when the test images are darkened, blurred, made noisy or JPEG-compressed. A COCO-pretrained baseline is compared with YOLO11n (M1), YOLO11s (M2) and a version of M2 further trained with those four corruptions as augmentation (M3). On 270 held-out clean images M3 reaches mAP@0.5 of 0.736, slightly below M1 (0.766) and M2 (0.755). M1 and M2 degrade severely: at the strongest level of each corruption they lose between 68% and 91% of mAP@0.5. M3 loses between 11% and 62%, scores higher than every other model on all twelve degraded test sets, and averages 0.618 across them against 0.359 for M2, the model it started from. An extra run with more training but no corruption augmentation gained far less, which suggests that the augmentation is the main reason, although we did not run a strict control. The result covers only simulated corruptions of the same families used in training. Most detection errors of M3 at confidence 0.25 are boxes with the wrong extent or missed defects, not wrong class labels.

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

We found no licence or terms of use for this dataset. The official database page [6] states none and asks users to cite the authors' work. The IEEE DataPort listing (DOI 10.21227/j84r-f770) also states none and requires a login to download. We use the data only for this coursework and do not redistribute it as a whole; a few images appear in the figures, in the demo apps and in our public code repository. **Instructor approval: [team to confirm].**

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
| Noise | Gaussian standard deviation per channel (nominal) | 10 | 25 | 50 |
| JPEG | quality | 50 | 25 | 10 |

Noise is added independently to three colour channels before the image is converted back to grey. The averaging reduces it: the measured grey-level standard deviation in the test images is about 6.7, 16.6 and 32.6 for L1 to L3, two thirds of the nominal values.

The L3 settings are deliberately harsh. A blur of 5 pixels or strong noise on a 200-pixel image removes much of the texture that defines several classes.

## 3. Method

### 3.1 Models

| ID | Architecture | Parameters | Starting weights | Epochs run (best) |
|---|---|---|---|---|
| B0 | YOLO11n | 2.6 M | COCO | none |
| M1 | YOLO11n | 2.6 M | COCO | 100 (93) |
| M2 | YOLO11s | 9.4 M | COCO | 100 (93) |
| M3 | YOLO11s | 9.4 M | M2 best weights | 99 (79) |
| M3-early | YOLO11n | 2.6 M | M1 best weights | 94 (74) |

M3 is the augmented model of the proposal. It starts from M2, which had the higher validation mAP@0.5 (0.759 against 0.721 for M1). M3-early is an earlier run that is not part of the proposal; we report it because it shows what further training without corruption does.

B0 keeps the 80-class COCO output layer, whose class indices have no relation to our six classes. Its near-zero score is expected by construction and only confirms that the pretrained model cannot be used directly. It does not measure how well pretrained features transfer.

### 3.2 Training configuration

Models were trained on a Google Colab T4 GPU with Ultralytics 8.4.220 [3, 4] at image size 640, batch size 16, early-stopping patience 20, the AdamW optimiser with initial learning rate 0.001, a linear schedule ending at 1% of that rate, three warm-up epochs and mosaic augmentation switched off for the last ten epochs. The saved weights are those of the epoch with the best validation mAP@0.5:0.95.

| Augmentation | M1, M2 and M3 | M3-early |
|---|---|---|
| hsv_h / hsv_s / hsv_v | 0.015 / 0.7 / 0.4 | 0.015 / 0.3 / 0.6 |
| Rotation (degrees) | 0 | 5 |
| Translate / scale | 0.1 / 0.5 | 0.05 / 0.3 |
| Horizontal flip | 0.5 | 0.5 |
| Mosaic / mixup | 1.0 / 0.0 | 0.5 / 0.1 |
| Random erasing / copy-paste | 0.4 / 0.0 | 0.3 / 0.1 |

Ultralytics applies random erasing to classification only, and copy-paste needs segmentation masks, so neither is expected to affect these detection runs.

**Corruption augmentation (M3 only).** With probability 0.5, a training sample receives one of four corruptions, chosen at random with a random strength: gamma darkening (0.1 to 1.0), Gaussian blur (sigma 0.5 to 5 pixels), Gaussian noise (standard deviation 5 to 50 per channel) or JPEG compression (quality 10 to 60). The 640-pixel training image is reduced to 200 pixels, corrupted with the same functions as the test sets, and enlarged again [5]. This transform replaces Ultralytics' default low-probability Albumentations transforms. Unlike the test images, training images keep the colour component of the noise. Ultralytics does not store custom transforms in the final model file; the definition is in `scripts/train.py`, with code unchanged from the script uploaded to Colab, and a one-epoch local run confirmed that it is applied. The other values in this section were read from the saved model files.

### 3.3 Departures from the proposal

- **Extra training.** M3 continues from M2 for up to 100 more epochs, so it has had about twice as much training as M1 or M2.
- **Additional run.** M3-early was started from M1 after comparing M1 and M2 on the test split (0.766 against 0.755), which the proposal did not allow, and used no blur, noise or compression. M3 replaces it and takes its starting weights from the validation comparison.
- **Own photographs.** The planned set of about 150 own images, its labelling guide and the label agreement check were not completed because of time.

### 3.4 Evaluation

We report precision, recall, mAP@0.5 and mAP@0.5:0.95 using Ultralytics validation. Precision and recall are taken at the confidence that maximises F1. Confusion matrices and the error analysis use a fixed confidence of 0.25.

An earlier version of our evaluation used a different split script from the training notebook. As a result 149 images in that test set had been used for training, and the scores were too high. All results here use the training split: rebuilding it locally reproduces the validation scores stored in the M1, M2, M3 and M3-early model files to within 0.005 mAP@0.5.

## 4. Results

### 4.1 Clean data

| Model | Val mAP@0.5 | Test precision | Test recall | Test mAP@0.5 | Test mAP@0.5:0.95 |
|---|---|---|---|---|---|
| B0 | not measured | 0.184 | 0.006 | 0.004 | 0.002 |
| M1 | 0.721 | 0.774 | 0.688 | 0.766 | **0.437** |
| M2 | **0.759** | **0.774** | 0.701 | 0.755 | 0.430 |
| M3 | 0.736 | 0.717 | 0.688 | 0.736 | 0.426 |
| M3-early | 0.742 | 0.737 | **0.718** | **0.778** | 0.410 |

![Overall scores on the clean test split](../results/plots/model_comparison.png)

M1 and M2 are close, and the larger YOLO11s showed no clear advantage over YOLO11n on this small dataset. M3 is 1.9 points below M2 in mAP@0.5 on the test split and 2.3 points below it on validation, with a much smaller difference in mAP@0.5:0.95. This is the price of corruption augmentation on clean images in our run. With 270 images per split and one training run per model, we do not treat gaps of one or two points as established.

### 4.2 Per-class results

| Test mAP@0.5 | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|
| M1 | 0.465 | 0.823 | 0.910 | 0.821 | 0.650 | 0.926 |
| M2 | 0.429 | 0.836 | 0.895 | 0.855 | 0.595 | 0.921 |
| M3 | 0.386 | 0.826 | 0.885 | 0.800 | 0.588 | 0.932 |
| M3-early | 0.544 | 0.803 | 0.894 | 0.821 | 0.697 | 0.909 |

![Per-class mAP@0.5 on the clean test split](../results/plots/per_class_map50.png)

Scratches and patches are among the easiest classes. Crazing is the hardest, followed by rolled-in scale. Both are textures spread over a region, with no sharp outline to place a box around. Compared with M2, M3 loses most on pitted surface and crazing.

![M3 confusion matrix at confidence 0.25](../results/confusion_matrices/M3/confusion_matrix.png)

*Figure: M3 confusion matrix. Confusion between defect classes is rare. Most mistakes are between a defect and background.*

![M3 precision-recall curves](../results/confusion_matrices/M3/BoxPR_curve.png)

*Figure: M3 precision-recall curves on the clean test split.*

### 4.3 Robustness

| Test set (mAP@0.5) | M1 | M2 | M3 | M3-early |
|---|---|---|---|---|
| Clean | 0.766 | 0.755 | 0.736 | **0.778** |
| Brightness L1 | 0.674 | 0.623 | **0.711** | 0.659 |
| Brightness L2 | 0.444 | 0.400 | **0.633** | 0.462 |
| Brightness L3 | 0.108 | 0.092 | **0.280** | 0.127 |
| Blur L1 | 0.614 | 0.586 | **0.731** | 0.585 |
| Blur L2 | 0.323 | 0.282 | **0.658** | 0.338 |
| Blur L3 | 0.248 | 0.204 | **0.547** | 0.274 |
| Noise L1 | 0.572 | 0.555 | **0.702** | 0.638 |
| Noise L2 | 0.249 | 0.249 | **0.604** | 0.294 |
| Noise L3 | 0.069 | 0.089 | **0.456** | 0.036 |
| JPEG L1 | 0.719 | 0.696 | **0.735** | 0.728 |
| JPEG L2 | 0.523 | 0.464 | **0.706** | 0.621 |
| JPEG L3 | 0.160 | 0.067 | **0.654** | 0.356 |
| Mean of the 12 degraded sets | 0.392 | 0.359 | **0.618** | 0.426 |

| Loss at L3, relative to clean | M1 | M2 | M3 | M3-early |
|---|---|---|---|---|
| Brightness | 85.9% | 87.9% | **61.9%** | 83.7% |
| Blur | 67.7% | 73.0% | **25.7%** | 64.8% |
| Noise | 90.9% | 88.2% | **38.1%** | 95.3% |
| JPEG | 79.2% | 91.1% | **11.2%** | 54.2% |

<div class="grid">
<img src="../results/plots/robustness_brightness.png" alt="Brightness">
<img src="../results/plots/robustness_blur.png" alt="Blur">
<img src="../results/plots/robustness_noise.png" alt="Noise">
<img src="../results/plots/robustness_jpeg.png" alt="JPEG compression">
</div>

**Without corruption augmentation.**

- Accuracy is lost quickly. The mildest level costs M1 and M2 between 5 and 20 points of mAP@0.5, and L2 blur or noise leaves both below 0.35.
- Strong noise and strong darkening are the most damaging: at L3 both are below 0.11.
- M2, the larger model, has the lowest average under degradation.

**With corruption augmentation (M3).**

- M3 scores highest on all twelve degraded sets. At L1 it loses at most 3.4 points relative to its own clean score.
- The largest gains over M2 are on JPEG L3 (0.654 against 0.067), blur L2 (0.658 against 0.282), noise L3 (0.456 against 0.089) and noise L2 (0.604 against 0.249).
- Strong darkening remains the weakest case. At brightness L3, M3 reaches 0.280, and its scores for crazing, inclusion and rolled-in scale are all below 0.09.
- Crazing stays fragile: M1 and M2 score 0.000 on it at blur L3, and M3 only 0.155.

**What explains the gain.** M3 and M2 share the architecture and the saved hyperparameters. They differ in the corruption augmentation and in the further training that M3 received. M3-early also received further training (from M1), with other augmentation, and raised the degraded-set average only from 0.392 to 0.426, against a rise from 0.359 to 0.618 for M3. We therefore think corruption augmentation is the main cause. This is not a controlled proof: we did not continue M2 without corruption, and each configuration was run once.

**Scope of the answer.** Matching augmentation recovered much of the lost accuracy at a small cost on clean images. The training strength ranges were chosen to cover the test levels, using the same corruption functions. These results say nothing about other kinds of fault, combined corruptions or real photographs.

## 5. Error analysis

`scripts/error_analysis.py` matches M3's test predictions (confidence 0.25) one-to-one with annotations of the same class at IoU of at least 0.5. Of 634 annotated defects, 431 are found. There are 156 false positives and 203 false negatives.

| Tag | Meaning | Count |
|---|---|---|
| fp_poor_box | Overlaps a defect (IoU 0.1 to 0.5) but not enough to match | 105 |
| fp_background | Overlaps no defect (IoU below 0.1) | 51 |
| fn_poor_box | Defect has an overlapping prediction that does not match | 87 |
| fn_missed | No overlapping prediction, normal size and contrast | 59 |
| fn_small | No overlapping prediction, box under 5% of the image | 39 |
| fn_low_contrast | No overlapping prediction, grey-level deviation under 15 | 18 |
| fp_duplicate, fp_wrong_class, fn_wrong_class | Second box on a matched defect, or well placed with the wrong label | 0 |

| Count by class | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
|---|---|---|---|---|---|---|
| False positives | 45 | 41 | 19 | 4 | 32 | 15 |
| False negatives | 67 | 38 | 19 | 25 | 49 | 5 |

![Correct detections](../results/error_analysis/M3/examples_correct.png)

![Images with errors](../results/error_analysis/M3/examples_errors.png)

*Figure: the first fully correct image and the first image with errors for each class, in file order.*

**Findings.**

- **Box extent is the largest single problem.** Poor boxes make up 67% of false positives and 43% of false negatives. The model often finds the right region but splits it, merges it or draws a different extent, as in the crazing and rolled-in scale examples. For diffuse defects the annotated extent is itself a judgement call.
- **Class labels are reliable.** No well-placed box carried the wrong class.
- **Crazing accounts for the most misses**: 67 of its 97 annotated defects are not matched.
- **Small inclusions are missed.** 21 of the 39 small-defect misses are inclusions.
- **Background alarms** make up 33% of false positives, most often reported as inclusion.
- **Compared with M3-early**, M3 raises fewer false alarms (156 against 195) and finds slightly fewer defects (431 against 440).

Possible next steps, none of which we have tested, are higher input resolution for narrow inclusions, clearer annotation rules for diffuse classes, and a confidence threshold chosen per class on validation data.

## 6. Demonstration

- **Gradio web app** (`demo/app.py`): upload an image and see boxes, class names, confidence scores and a defect count.
- **Phone app** (`mobile/`, React Native with Expo): take a photo or upload one; a FastAPI server (`api/server.py`) on a laptop runs M3 and returns the boxes.

The phone app has been run on a real phone. With M3 loaded, the server found the correct class in one test image of each of the six classes. This is a functional check, not a measure of accuracy, which we have not measured on camera photos. The model saw only close-up grayscale NEU-DET images, so results on other surfaces, or on photos of a screen, should not be trusted.

## 7. Limitations

- All data comes from one source with controlled imaging. We have no evidence about other mills, cameras or metals.
- Own photographs were not collected, so the gap between benchmark and real-world images, a central aim of the proposal, was not measured.
- Degradations are simulated, applied one at a time and may not resemble real camera faults. M3 was trained on the same four families it is tested on, so its robustness to other faults is unknown.
- There is no run that continues M2 without corruption augmentation, so the share of M3's gain due to extra training is not measured exactly.
- One training run per model and 270 test images give no estimate of variation between runs.
- The test split was evaluated more than once: to choose M3-early's starting weights, again after correcting the evaluation split, and again for M3, which was trained after the other results were known.
- Crazing and rolled-in scale detection is too weak to rely on.

## 8. Ethics and responsible use

- **Intended role.** Output is advisory. A missed defect can pass faulty material and a false alarm can scrap good material, so a qualified person must make the decision.
- **Over-trust.** Confidence scores are not calibrated probabilities. Showing boxes can encourage inspectors to look only where the tool points.
- **Operating conditions.** M1 and M2 fail sharply on poor images, and even M3 loses most of its accuracy on strongly darkened ones. The tool should not be used without checking image quality.
- **Privacy.** The dataset shows only steel surfaces. We collected no photographs of people or private places. The phone app sends images only to the server address entered in the app, over an unencrypted local connection, and the server code does not save them.
- **Licensing.** The dataset licence is unconfirmed (section 2.2). Ultralytics YOLO11 is distributed under AGPL-3.0, which would apply to any redistribution or networked product built from this work.

## 9. AI-use disclosure

| Date | Tool | Used for |
|---|---|---|
| 28 Nov 2026 | Claude Code | Project scaffold, data, training and evaluation scripts, Colab notebook |
| 29 Nov 2026 | Claude Code | Robustness runs, plots, first error analysis and report draft, API server and phone app |
| 29 Nov 2026 | Claude Code | Audit that found the mismatched evaluation split and errors in the first report; corrected scripts, reran evaluation, rewrote this report and prepared slides |
| 29 Nov 2026 | Claude Code | Corruption augmentation code and retraining notebook; checks and evaluation of the retrained M3; update of this report and the slides |
| 29 Nov 2026 | Claude Code | Setup check on a fresh copy of the code, reference and licence check, fixes to the requirements and demo, new app screenshots |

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
2. Y. He, K. Song, Q. Meng and Y. Yan, "An end-to-end steel surface defect detection approach via fusing multiple hierarchical features," *IEEE Transactions on Instrumentation and Measurement*, vol. 69, no. 4, pp. 1493-1504, 2020.
3. G. Jocher and J. Qiu, Ultralytics YOLO11, 2024. https://github.com/ultralytics/ultralytics
4. R. Khanam and M. Hussain, "YOLOv11: An overview of the key architectural enhancements," arXiv:2410.17725, 2024.
5. A. Buslaev et al., "Albumentations: Fast and flexible image augmentations," *Information*, vol. 11, no. 2, art. 125, 2020.
6. K. Song, NEU surface defect database, Northeastern University. http://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm (accessed 29 November 2026).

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
