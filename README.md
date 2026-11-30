# Parkinson's Spiral Drawing Screening Aid

CNN and transfer-learning based screening of hand-drawn spirals, evaluated with strict patient-level cross-validation.

MCA Mini-Project by Neeraj N (Reg. No: TKM25MCA-2042), Department of Computer Applications,
TKM College of Engineering, Kollam. Affiliated to APJ Abdul Kalam Technological University,
October 2026. Guide: Prof. Vaheetha Salam.

[![Dataset](https://img.shields.io/badge/Dataset-NewHandPD%20%2B%20HandPD-orange)]()
[![Accuracy](https://img.shields.io/badge/Ensemble%20Accuracy-94.46%25-brightgreen)]()
[![Recall](https://img.shields.io/badge/Ensemble%20Recall-99.29%25-red)]()
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> This is a screening aid, not a diagnostic device. It flags spirals for clinical follow-up.
> It cannot diagnose Parkinson's disease and cannot separate it from essential tremor or
> other movement disorders.

## Overview

Early Parkinson's motor symptoms such as bradykinesia and micrographia show up as visible
distortion in hand-drawn spirals, which makes spiral analysis a cheap screening signal.
Most published spiral classifiers report accuracies near 98%, but those numbers come from
image-level splits where the same patient appears in both training and test sets.
Splitting by patient instead drops such numbers by 30 to 50 points. This project measures
performance under that stricter protocol:

- NewHandPD + HandPD merged into 632 images from 158 patients (420 PD, 212 healthy)
- 5-fold `StratifiedGroupKFold` grouped by patient ID, with zero patient overlap asserted
  for every fold
- Four classifiers compared: a logistic regression baseline, a small CNN trained from
  scratch, a frozen-base MobileNetV2, and a three-way ensemble
- Bootstrap 95% confidence intervals (2,000 resamples) and exact McNemar tests on all pairs
- Grad-CAM plausibility check across the full corpus

The ensemble reaches 94.46% accuracy, 99.29% recall (3 misses out of 420 PD cases) and
0.985 AUC, significantly better than every individual model (p < 0.001).

## System architecture

![System architecture](reports/figures/System_arch.png)

Data preparation (blue), three parallel model branches (green), the three-way ensemble
(purple), and evaluation with the Streamlit demo (orange).

## Results

| Model | Accuracy (%) | Recall (%) | Precision (%) | F1 | AUC |
|---|---|---|---|---|---|
| LR baseline | 78.80 | 80.24 | 86.86 | 0.8342 | 0.8539 |
| CNN v4 (~110K params) | 81.49 | 97.86 | 79.19 | 0.8754 | 0.8580 |
| MobileNetV2 (frozen base) | 89.40 | 93.57 | 90.76 | 0.9215 | 0.9590 |
| Ensemble | **94.46** | **99.29** | **92.87** | **0.9597** | **0.9852** |

Bootstrap 95% CIs on accuracy: LR [0.7547, 0.8196], CNN [0.7832, 0.8434],
MobileNetV2 [0.8703, 0.9177], ensemble [0.9256, 0.9620].

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| LR baseline | 161 | 51 | 83 | 337 |
| CNN v4 | 104 | 108 | 9 | 411 |
| MobileNetV2 | 172 | 40 | 27 | 393 |
| Ensemble | 180 | 32 | 3 | 417 |

McNemar tests: the 110K-parameter CNN is not significantly better than the 6-parameter LR
baseline (p = 0.2494). MobileNetV2 beats both (p < 0.001). The ensemble beats every
individual model, including MobileNetV2 (p = 5.8e-5).

![ROC curves, all models](reports/figures/roc_curves_all.png)

The ensemble curve dominates every individual model across the whole false-positive range.

## Dataset

| Property | Value |
|---|---|
| Sources | NewHandPD (2018) + HandPD (2016) |
| Images | 632 (420 PD, 212 healthy) |
| Patients | 158 (105 PD, 53 healthy) |
| Class ratio | 66.5% PD / 33.5% healthy |
| Storage | `data/raw/Merged/PatientSpiral/`, `data/raw/Merged/HealthySpiral/` (not committed) |

![Sample spiral drawings](reports/figures/sample_images.png)

Sample spirals: healthy (top row) vs Parkinson's (bottom row).

![Class distribution](reports/figures/class_distribution.png)

The 2:1 class imbalance is handled inside each training fold by oversampling.

![Test set composition per fold](reports/figures/fold_distribution.png)

Five folds, each holding out a disjoint set of patients. The remaining EDA figures (images
per patient, original image sizes, pixel distribution) are in `reports/figures/`.

## Method

Preprocessing: grayscale, resize to 256x256 with area interpolation, normalise to [0, 1].
No augmentation, it amplified majority-class collapse in early experiments.

Handcrafted features (input to the LR baseline):

| Feature | Measures |
|---|---|
| Radius deviation | CV of residuals against a fitted Archimedean spiral |
| Stroke smoothness | mean second-derivative magnitude, normalised |
| Stroke entropy | Shannon entropy of the direction histogram |
| Intersection count | skeleton branch points (self-crossings) |
| Mean squared displacement | spread from centroid (micrographia proxy) |

Models:

1. LR baseline: 5 standardised features, `class_weight='balanced'`, 6 parameters.
2. CNN v4 (~110K params): three conv blocks (32/64/128 filters with ReLU and max pooling),
   global average pooling, dense(64) head with dropout. BatchNorm and L2 are deliberately
   omitted, the earlier versions that used them collapsed to majority-class prediction.
3. MobileNetV2: frozen ImageNet base (~3.5M params) plus GAP, dense(64), dropout(0.4) and
   a sigmoid head. About 8K trainable parameters.
4. Ensemble: `P = (P_LR + P_CNN + P_MobileNetV2) / 3`, threshold 0.5. Plain averaging, no
   weights, no stacking.

| | LR | CNN v4 | MobileNetV2 |
|---|---|---|---|
| Class balancing | class_weight | oversampling | oversampling |
| Optimiser | - | Adam (lr=1e-4) | Adam (lr=1e-4) |
| Epochs | - | 60 | 40 |
| Batch size | - | 16 | 16 |

Oversampling happens inside the training portion of each fold only, with healthy images
duplicated with replacement until the classes are 50/50. The held-out fold is never
oversampled, and all reported metrics are pooled out-of-fold predictions.

## Grad-CAM

Stroke attention ratio = mean heatmap intensity on the stroke divided by the intensity on
the stroke plus background. Above 0.5 means the model focuses on the drawn stroke.

| Metric | CNN v4 | MobileNetV2 |
|---|---|---|
| Stroke attention ratio (mean) | 0.8985 | 0.3219 |
| Pearson r vs radius deviation | -0.1498 | -0.1513 |
| p-value | 0.0002 | 0.0001 |

![CNN Grad-CAM](reports/gradcam/sample_heatmaps_cnn.png)

CNN v4: sharp on-stroke focus (89.85%, a 5.78x concentration over its area share).

![MobileNetV2 Grad-CAM](reports/gradcam/sample_heatmaps_mobilenet.png)

MobileNetV2: diffuse attention (32.19%). ImageNet-pretrained features fire on broader
visual primitives, and the pattern is still genuinely discriminative.

![Attention vs irregularity, CNN](reports/gradcam/scatter_stroke_vs_radius_cnn.png)

![Attention vs irregularity, MobileNetV2](reports/gradcam/scatter_stroke_vs_radius_mobilenet.png)

Both models show a weak but significant negative correlation between stroke attention and
spiral irregularity (r about -0.15, p < 0.001, n = 632). The two networks look at the
images differently, which is why averaging their probabilities works.

## Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

![Screening Demo page](reports/figures/screening_demo.png)

Screening Demo: upload a spiral or pick a random sample and see all four model
probabilities, the ensemble verdict, and the five handcrafted features with percentile
ranks.

![Model Details page](reports/figures/model_details.png)

Model Details: metrics tables, confusion matrices and McNemar results, sized for
projector viewing during the viva.

## Key findings

1. Transfer learning beats from-scratch training on small data. The 110K-parameter CNN
   could not significantly beat the 6-parameter LR baseline (p = 0.2494). Frozen
   MobileNetV2 beat both (p < 0.001).
2. The three-way ensemble is the best model: 94.46% accuracy, 99.29% recall, 0.985 AUC,
   missing only 3 of 420 PD cases.
3. Oversampling was essential. Class weights combined with BatchNorm, L2 and augmentation
   collapsed early CNN versions to majority-class prediction.
4. Grad-CAM shows the two networks use different strategies (sharp vs diffuse attention),
   which explains the ensemble gain.

## Limitations

- 632 images from 158 patients, a multi-site cohort would tighten the confidence intervals
- Static images only, no pen speed or pressure
- Cannot distinguish Parkinson's from essential tremor
- Grad-CAM is post-hoc, it shows where the model looks, not what it uses

## Repository structure

```
parkinsons-spiral-drawing-screening-aid/
├── src/
│   ├── data_loader.py        dataset loading, preprocessing, patient-level CV splits
│   ├── features.py           handcrafted geometric feature extractors
│   ├── model.py              CNN v4 and MobileNetV2 builders
│   ├── train.py              5-fold patient-level CV training
│   ├── evaluate.py           OOF metrics, bootstrap CIs, McNemar tests
│   ├── gradcam.py            Grad-CAM heatmaps and stroke attention analysis
│   └── plot_roc.py           ROC curve plotting
├── app/
│   └── streamlit_app.py      two-page web demo
├── notebooks/
│   └── eda.py                exploratory analysis, writes reports/figures/
├── data/
│   ├── raw/Merged/           spiral images, not committed
│   └── processed/            generated arrays and weights, see its README
├── reports/
│   ├── figures/              EDA, architecture, ROC and app figures
│   └── gradcam/              heatmaps, scatter plots, correlation tables
├── tests/                    planned unit tests, see its README
├── IMPLEMENTATION_PLAN.md    phased build plan
├── requirements.txt
└── LICENSE
```

## Setup

```bash
git clone https://github.com/Neeraj10687/parkinsons-spiral-drawing-screening-aid.git
cd parkinsons-spiral-drawing-screening-aid

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Place the merged dataset (not committed) at:

```
data/raw/Merged/PatientSpiral/    420 PD spirals
data/raw/Merged/HealthySpiral/    212 healthy spirals
```

Run the pipeline from the repo root:

```bash
python notebooks/eda.py       # writes reports/figures/
python -m src.train           # 5-fold patient-level CV, all three models
python -m src.evaluate        # metrics, bootstrap CIs, McNemar, ROC
python -m src.plot_roc        # ROC curves to data/processed/
python -m src.gradcam         # heatmaps and attention stats to reports/gradcam/

streamlit run app/streamlit_app.py
```

Training was done on Google Colab. The models are small enough to retrain on CPU if
needed. See `IMPLEMENTATION_PLAN.md` for the phased build plan the project followed.

## References

1. Pereira, C.R. et al. (2016). A Step Towards the Automated Diagnosis of Parkinson's
   Disease. Pattern Recognition, 106. (HandPD dataset)
2. Pereira, C.R. et al. (2018). Deep-Learning-Aided Diagnosis of Parkinson's Disease.
   IEEE TBME, 65(7). (NewHandPD dataset)
3. Zham, P. et al. (2017). Efficacy of Guided Spiral Drawing in the Classification of
   Parkinson's Disease. IEEE TNSRE, 25(8).
4. Sandler, M. et al. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.
5. Selvaraju, R.R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks. ICCV.
6. Pragadeeswaran, S. and Kannimuthu, S. (2024). A Review on Parkinson's Disease Detection
   Using Spiral Drawings. Biomedical Signal Processing and Control, 96.

## License

MIT, see [LICENSE](LICENSE).
