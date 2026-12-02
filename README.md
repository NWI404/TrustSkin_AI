# TrustSkin AI

**An academic deep-learning prototype for multi-class skin-lesion image classification.**

TrustSkin AI uses EfficientNet-B0, PyTorch and Streamlit to demonstrate image classification across nine skin-related categories.

> **Medical disclaimer:** This is an academic prototype, not a medical device or diagnostic system. It must not be used to diagnose, exclude, screen for, or make treatment decisions about skin cancer or any other medical condition. Consult a qualified healthcare professional for medical assessment.

## Project Overview

- Architecture: EfficientNet-B0
- Framework: PyTorch
- Interface: Streamlit
- Input: RGB skin image
- Model input: 224 × 224 pixels
- Output: Nine-class probability distribution
- Checkpoint: `models/trustskin_efficientnet_b0_e04_epoch30.pt`
- Inference uses a frozen checkpoint; the application does not train the model.

## Classification Categories

1. Actinic keratosis
2. Basal cell carcinoma
3. Benign keratosis
4. Dermatofibroma
5. Healthy skin
6. Melanoma
7. Monkeypox
8. Nevus
9. Vascular lesion

These are model output labels, not confirmed diagnoses.

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install compatible PyTorch and Torchvision versions from:

https://pytorch.org/get-started/locally/

Install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the application:

```powershell
python -m streamlit run app.py
```

## Validation Results

Evaluation on 3,872 validation images:

| Metric | Result |
|---|---:|
| Accuracy | 80.89% |
| Balanced accuracy | 84.69% |
| Macro precision | 80.64% |
| Macro recall | 84.69% |
| Macro F1-score | 82.23% |
| Weighted F1-score | 80.70% |
| Macro ROC-AUC | 97.53% |

### Important Melanoma Limitation

| Metric | Result |
|---|---:|
| Precision | 80.26% |
| Recall | 68.54% |
| F1-score | 73.94% |
| False negatives | 280 |

The melanoma recall result is a significant limitation. The model missed a substantial proportion of melanoma images in this validation evaluation. Overall accuracy and ROC-AUC do not establish that the model can safely rule out melanoma.

## Limitations

- Clinical diagnostic performance has not been established.
- External and prospective clinical validation are required.
- Patient-level and lesion-level independence of the validation split has not been established.
- Generalization to other hospitals, cameras and populations has not been demonstrated.
- Model probabilities are not calibrated clinical risk estimates.
- Grad-CAM visualizations are qualitative inspection aids, not proof of causal explanations.
- Dataset licensing and attribution must be checked with original providers.

## Project Documentation

- Final report: `reports/TrustSkin_AI_Final_Project_Report_v1.docx`
- Presentation: `presentation/TrustSkin_AI_Final_Presentation_9_Slides.pptx`
- Evaluation: `reports/final_evaluation_package/FINAL_EVALUATION_SUMMARY.md`
- Model manifest: `models/model_manifest.json`
- Environment: `ENVIRONMENT_TESTED.md`

## Dataset and Licensing

The dataset is not included. Users must obtain datasets from their original providers and verify applicable licenses, permissions, attribution and redistribution restrictions.

## Intended Use

This repository is intended for academic learning, software demonstration and research discussion. It is not intended for clinical diagnosis, screening, triage, treatment selection or other medical decision-making.

No open-source license is granted by this repository unless a separate license file is added.