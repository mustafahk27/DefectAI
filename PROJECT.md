# DefectAI – Project Tracker

**Course deadline:** Week 16 presentation
**Team:** Mustafa Hussain Khan · Syed Attique · Moiz

## Status

| Item | Status |
|------|--------|
| Dataset conversion and 1260/270/270 split | Done |
| B0, M1, M2 training | Done |
| M3 training (earlier configuration, no blur/noise/JPEG augmentation) | Done |
| M3 retraining with corruption augmentation | Ready to run on Colab, not run |
| Degraded test sets, evaluation, curves, confusion matrices | Done on the corrected split |
| Error analysis | Done |
| Gradio demo | Done |
| Phone app and API server | Done, run on a phone |
| Report (`report/DefectAI_report.pdf`) | Draft complete, team fields open |
| Slides (`report/DefectAI_slides.pptx`) | Draft complete |
| Own photos, labelling guide, agreement check | Skipped (time) |

## Left for the team

- [ ] Confirm instructor approval for the dataset (report section 2.2)
- [ ] Fill in who checked what and each member's contribution (report sections 9 and 10)
- [ ] Optionally retrain M3, then re-evaluate and update report and slides
- [ ] Rebuild the PDF after editing: `python scripts/build_report.py`
- [ ] Share model weights (Drive link in the submission)
- [ ] Have a second member follow the README from scratch
- [ ] Rehearse the 10-minute presentation and prepare for the individual oral defense

## Decisions and history

- 29 Nov 2026: evaluation had used a different split from training (149 of 292 test images were training images, and images were duplicated). `scripts/prepare_dataset.py` now reproduces the training split; all results were regenerated.
- The first error analysis labelled every unmatched false positive "duplicate". The tags were redefined; only 4 true duplicates exist.
- Commands: see `README.md`.
