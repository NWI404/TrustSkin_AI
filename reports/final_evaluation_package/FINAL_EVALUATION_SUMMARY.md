# TrustSkin AI ? Final Model Evaluation

Package generated: 2026-12-02 18:22:06

## 1. Selected model

- Model: EfficientNet-B0
- Experiment: E04 ? Phase 5 regularized training
- Selected checkpoint epoch: 30
- Input size: 224 ? 224
- Number of classes: 9
- Evaluation split: validation
- Training performed during Phase 6: No
- Test split accessed during Phase 6: No

## 2. E04 final validation performance

| Metric | Result |
|---|---:|
| Accuracy | 80.89% |
| Balanced accuracy | 84.69% |
| Macro precision | 80.64% |
| Macro recall | 84.69% |
| Macro-F1 | 82.23% |
| Weighted F1 | 80.70% |
| Macro ROC-AUC (OVR) | 97.53% |
| Macro average precision | 89.53% |
| ECE (15 bins) | 4.76% |
| Multiclass Brier score | 0.2790 |

The validation confusion matrix contains 3,132 correct predictions out of 3,872 images (80.8884% accuracy).

## 3. Phase 6 controlled perturbation evaluation

All conditions were evaluated on the same 3,872-image validation split. The transformations are synthetic stress tests, not clinical acquisition simulations.

| Condition | Accuracy | Macro-F1 | Prediction stability |
|---|---:|---:|---:|
| original | 80.89% | 82.23% | ? |
| brightness | 81.12% | 82.53% | 93.34% |
| contrast | 80.27% | 81.31% | 93.67% |
| blur | 80.42% | 81.95% | 96.05% |
| jpeg | 80.29% | 81.57% | 93.31% |
| noise | 79.24% | 79.84% | 89.80% |
| saturation | 80.48% | 81.41% | 94.11% |
| hue | 79.98% | 81.21% | 91.66% |

### Perturbation settings

- Brightness factor: 0.8
- Contrast factor: 0.8
- Gaussian blur radius: 1.0
- JPEG quality: 65
- Added pixel-noise standard deviation: 8.0 (0?255 scale)
- Saturation factor: 0.8
- Hue shift: 0.025 fraction

### Interpretation

Noise caused the largest measured decline among the tested perturbations: accuracy decreased to 79.24% and macro-F1 to 79.84%. Hue shift reduced accuracy to 79.98%. Blur had the highest prediction stability rate at 96.05%. These findings apply only to the tested transformations and this validation split.

## 4. Selective prediction analysis

| Confidence threshold | Coverage | Accepted images | Accuracy on accepted images |
|---:|---:|---:|---:|
| 0.5 | 87.14% | 3374 | 86.34% |
| 0.6 | 77.43% | 2998 | 89.23% |
| 0.7 | 66.86% | 2589 | 92.16% |
| 0.8 | 52.43% | 2030 | 94.83% |
| 0.9 | 28.90% | 1119 | 97.41% |

Higher confidence thresholds increased accuracy among accepted validation images while reducing coverage. These thresholds are descriptive; choosing an operating threshold using this same validation set can overfit.

## 5. Important class-level observation

Melanoma validation performance in E04:

- Precision: 80.2632%
- Recall: 68.5393%
- F1-score: 73.9394%

Refer to `E04_validation/FINAL_VALIDATION_classification_report.txt` for the complete per-class results. In particular, melanoma recall is a material limitation and must not be hidden by aggregate metrics.

## 6. Evaluation limitations

- Validation results are not independent final-test estimates.
- The validation split is image-level; patient/lesion independence is not established.
- Perturbations are controlled synthetic stress tests, not clinical acquisition simulations.
- Grad-CAM is qualitative and does not establish causal explanation or lesion localization.
- Threshold results are descriptive; selecting thresholds based on this validation set can overfit.
- The project history includes an earlier E03 experiment that accessed the test split. Therefore, the test set cannot be described as pristine or completely untouched across the entire project.
- Validation performance is not a substitute for external or prospective clinical validation.
- This is an academic image-classification prototype, not a medical diagnostic device.

## 7. Included artifacts

- `E04_validation/`: final validation metrics, classification report, confusion matrix, ROC/PR curves, reliability plot, and prediction archive.
- `Phase6_reliability_robustness/`: Phase 6 CSV results, plots, reliability analysis, selective-prediction analysis, and Grad-CAM examples.
- `model_manifest.json`: frozen model metadata and checkpoint identification.

The model weights and dataset are not included in this evaluation package.
