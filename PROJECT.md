# DefectAI – Project Tracker

**Course deadline:** Week 16 presentation
**Team:** Mustafa Hussain Khan · Syed Attique · Moiz

## Status

| Item | Status |
|------|--------|
| Dataset conversion and 1260/270/270 split | Done |
| B0, M1, M2 training | Done |
| M3 training with corruption augmentation | Done, evaluated |
| M3-early (older run without corruption, kept for comparison) | Done |
| Degraded test sets, evaluation, curves, confusion matrices | Done on the corrected split |
| Error analysis | Done |
| Gradio demo | Done |
| Phone app and API server | Done, run on a phone |
| Report (`report/DefectAI_report.pdf`) | Draft complete, team fields open |
| Slides (`report/DefectAI_slides.pptx`) | Complete, layout checked in PowerPoint |
| Own photos, labelling guide, agreement check | Skipped (time) |

## Left for the team

- [ ] Confirm instructor approval for the dataset (report section 2.2)
- [ ] Fill in who checked what and each member's contribution (report sections 9 and 10)
- [ ] Check the phone app with the new M3 on a real phone
- [ ] Rebuild the PDF after editing: `python scripts/build_report.py`
- [ ] Upload `DefectAI_weights.zip` to Google Drive and add the link to the README and submission
- [ ] Have a second member follow the README from scratch
- [ ] Rehearse the 10-minute presentation and prepare for the individual oral defense

## Decisions and history

- 29 Nov 2026: evaluation had used a different split from training (149 of 292 test images were training images, and images were duplicated). `scripts/prepare_dataset.py` now reproduces the training split; all results were regenerated.
- 29 Nov 2026: M3 retrained with corruption augmentation. The older M3 weights and results were renamed `M3_early`.
- The first error analysis labelled every unmatched false positive "duplicate". The tags were redefined; only 4 true duplicates exist.
- 29 Nov 2026: setup tested on a fresh clone with the weights zip and a copy of the raw data. Split and degraded images were identical and M3 scores matched. The Kaggle download step was not run.
- 29 Nov 2026: `requirements.txt` gained kaggle, six, markdown, pypdf and python-pptx.
- Commands: see `README.md`.
