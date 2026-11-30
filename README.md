<div align="center">

# Parkinson's Spiral Drawing Screening Aid

**CNN & Transfer-Learning-Based Screening of Hand-Drawn Spirals — with Honest, Patient-Level Evaluation**

*Master of Computer Applications (MCA) Mini-Project*

**Neeraj N** — Reg. No: TKM25MCA-2042
Department of Computer Applications, TKM College of Engineering, Kollam
Affiliated to APJ Abdul Kalam Technological University — October 2026

*Under the guidance of* **Prof. Vaheetha Salam** (Internal Supervisor)

[![Project](https://img.shields.io/badge/Project-MCA%20Mini--Project-blue)]()
[![Dataset](https://img.shields.io/badge/Dataset-NewHandPD%20%2B%20HandPD-orange)]()
[![Best Accuracy](https://img.shields.io/badge/Ensemble%20Accuracy-94.46%25-brightgreen)]()
[![Recall](https://img.shields.io/badge/Recall-99.29%25-red)]()
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> **Disclaimer:** This is a screening aid, not a diagnostic device. It flags spirals for
> clinical follow-up — it cannot diagnose Parkinson's disease and cannot distinguish it
> from essential tremor or other movement disorders.

</div>

---

## Abstract

Parkinson's disease affects over ten million people worldwide. Early motor symptoms —
bradykinesia and micrographia — manifest as visible distortions in hand-drawn spirals,
making spiral-drawing analysis an attractive low-cost screening signal. Most published
spiral-PD classifiers report accuracies near 98%, but those numbers are computed on
image-level splits where the same patient appears in both training and test sets.
Subject-level splitting deflates such numbers by thirty to fifty percentage points.

This project builds an honest, subject-independent screening aid and quantifies real
performance under strict patient-level cross-validation:

- Merges NewHandPD + HandPD into **632 images from 158 patients** (420 PD, 212 healthy)
- Evaluates with **5-fold StratifiedGroupKFold** CV — zero patient overlap verified per fold
- Compares **four classifiers**: LR baseline, from-scratch CNN (~110K params), frozen-base
  MobileNetV2, and a three-way probability-averaging ensemble
- Reports bootstrap 95% CIs (2,000 resamples) and pairwise McNemar significance tests
- Includes a quantitative Grad-CAM plausibility check on the full 632-image corpus

**Headline result:** the ensemble achieves **94.46% accuracy**, **99.29% recall**
(3 misses of 420 PD cases), and **0.985 AUC** — significantly better than every individual
model (p < 0.001).

---

## System Architecture

![System Architecture](docs/images/fig3_1_system_architecture.png)

Blue boxes: data preparation. Green boxes: three parallel model branches (LR, CNN, MobileNetV2).
Purple: three-way ensemble. Orange: evaluation and demo.

---

## Dataset

| Property | Value |
|----------|-------|
| Sources | NewHandPD (2018) + HandPD (2016) |
| Total images | 632 |
| Unique patients | 158 |
| PD | 420 images / 105 patients (66.5%) |
| Healthy | 212 images / 53 patients (33.5%) |
| ID scheme | `N`-prefixed (NewHandPD) / `O`-prefixed (HandPD) |
| Storage | `data/raw/Merged/PatientSpiral/` + `data/raw/Merged/HealthySpiral/` |

Patient-level CV: 5-fold `StratifiedGroupKFold` grouped by patient ID. Zero patient overlap
is asserted for every fold at the start of every run.

---

## Methodology

### Preprocessing

1. Convert to grayscale
2. Resize to 256 x 256 (area interpolation)
3. Normalise to [0, 1]

No augmentation (it amplified majority-class collapse in earlier experiments). Class balance
is handled by oversampling.

### Handcrafted Geometric Features

| Feature | Definition | Higher means |
|---------|-----------|--------------|
| Radius Deviation | CV of residuals vs fitted Archimedean spiral | More irregular shape |
| Stroke Smoothness | Mean 2nd-derivative magnitude, normalised | Jerkier stroke |
| Stroke Entropy | Normalised Shannon entropy of direction histogram | More random directions |
| Intersection Count | Skeleton branch points | More self-crossings |
| Mean Squared Displacement | Mean squared distance from centroid | Larger spiral (lower = micrographia) |

### Model Architectures

**1) LR Baseline** — 5 standardised features, `class_weight='balanced'`, 6 parameters.

**2) CNN v4 (~110K params):**

| Layer | Output shape | Parameters |
|-------|-------------|------------|
| Conv2D(32) + ReLU + MaxPool + Dropout(0.25) | 128x128x32 | 320 |
| Conv2D(64) + ReLU + MaxPool + Dropout(0.25) | 64x64x64 | 18,496 |
| Conv2D(128) + ReLU + MaxPool | 32x32x128 | 73,856 |
| GAP + Dense(64) + Dropout(0.4) + Dense(1, sigmoid) | 1 | 8,321 |

BatchNorm and L2 are deliberately omitted — v1-v3 using them collapsed to majority-class
prediction. v4 relies solely on oversampling.

**3) MobileNetV2 (transfer learning)** — frozen ImageNet base (~3.5M params) + custom head:
GAP → Dense(64) → Dropout(0.4) → Dense(1). Only ~8K trainable parameters.

### Training Protocol

| | LR | CNN v4 | MobileNetV2 |
|--|----|--------|-------------|
| Class balancing | class_weight | oversampling | oversampling |
| Optimiser | — | Adam (lr=1e-4) | Adam (lr=1e-4) |
| Epochs | — | 60 | 40 |
| Batch size | — | 16 | 16 |

Oversampling: within each fold's training set only, healthy images are duplicated with
replacement until healthy = PD (50/50). The un-oversampled test set is used for prediction.

### Ensemble Method

```
P_ensemble = (P_LR + P_CNN + P_MobileNetV2) / 3    threshold: 0.5
```

Plain averaging — no weights, no stacking, zero tunable hyperparameters. The three models
make uncorrelated errors; averaging cancels the noise.

### Evaluation

- Pooled out-of-fold predictions (one prediction per image from the fold that held it out)
- Accuracy, precision, recall, F1, AUC
- Bootstrap 95% CIs (2,000 resamples)
- Exact McNemar test on all six pairwise comparisons
- Grad-CAM with stroke attention ratio

---

## Results

### Performance Comparison

| Model | Accuracy (%) | Recall (%) | Precision (%) | F1 | AUC |
|-------|:---:|:---:|:---:|:---:|:---:|
| LR Baseline | 78.80 | 80.24 | 86.86 | 0.8342 | 0.8539 |
| CNN v4 | 81.49 | 97.86 | 79.19 | 0.8754 | 0.8580 |
| MobileNetV2 | 89.40 | 93.57 | 90.76 | 0.9215 | 0.9590 |
| **Ensemble** | **94.46** | **99.29** | **92.87** | **0.9597** | **0.9852** |

95% CIs on accuracy: LR [0.7547, 0.8196] · CNN [0.7832, 0.8434] · MobileNetV2 [0.8703, 0.9177] ·
Ensemble [0.9256, 0.9620] — no overlap.

### Confusion Matrices

| Model | TN | FP | FN | TP |
|-------|:--:|:--:|:--:|:--:|
| LR Baseline | 161 | 51 | 83 | 337 |
| CNN v4 | 104 | 108 | 9 | 411 |
| MobileNetV2 | 172 | 40 | 27 | 393 |
| **Ensemble** | **180** | **32** | **3** | **417** |

### Statistical Significance (McNemar)

| Comparison | p-value | Significant? |
|-----------|:-------:|:---:|
| CNN vs LR | 0.2494 | No |
| MobileNetV2 vs LR | < 0.001 | Yes |
| MobileNetV2 vs CNN | 2x10^-6 | Yes |
| Ensemble vs LR | < 0.001 | Yes |
| Ensemble vs CNN | < 0.001 | Yes |
| Ensemble vs MobileNetV2 | 5.8x10^-5 | Yes |

### ROC Curves

![ROC Curves](docs/images/fig4_1_roc_curves.png)

The ensemble (dashed purple) dominates all individual models across the entire
false-positive range.

---

## Grad-CAM Explainability

Stroke attention ratio: `mean_stroke(H) / (mean_stroke(H) + mean_background(H))`.
Above 0.5 = model focuses on the stroke; below 0.5 = red flag for shortcut learning.

| Metric | CNN v4 | MobileNetV2 |
|--------|:------:|:-----------:|
| Stroke attention ratio (mean) | 0.8985 | 0.3219 |
| Pearson r vs radius_deviation | -0.1498 | -0.1513 |
| p-value | 0.0002 | 0.0001 |

### Heatmaps

![CNN Grad-CAM](docs/images/fig4_2_gradcam_cnn_heatmaps.png)

CNN v4: sharp stroke focus (89.85% on-stroke, 5.78x concentration over area share).

![MobileNetV2 Grad-CAM](docs/images/fig4_3_gradcam_mobilenet_heatmaps.png)

MobileNetV2: diffuse attention (32.19%) — uses ImageNet-pretrained features that fire on
broader visual primitives. Still achieves higher accuracy; the diffuse pattern is genuinely
discriminative, not a shortcut.

### Attention vs Irregularity

![CNN Scatter](docs/images/fig4_4_scatter_cnn.png)
![MobileNetV2 Scatter](docs/images/fig4_5_scatter_mobilenet.png)

Both show a weak but significant negative correlation between stroke attention and spiral
irregularity (r = -0.15, p < 0.001 on n = 632).

---

## Streamlit Web Application

### Screening Demo page

![Screening Demo](docs/images/fig5_2_streamlit_screening_demo.png)

Upload a spiral image or pick a random sample. See all four model predictions, the ensemble
verdict, and the five handcrafted feature values with percentile ranks.

### Model Details page

![Model Details](docs/images/fig5_1_streamlit_model_details.png)

Performance comparison table, confusion matrices, McNemar tests, and architecture
descriptions — laid out for projector-friendly viva viewing.

Run locally:

```bash
streamlit run app/streamlit_app.py
```

---

## Key Findings

1. **Transfer learning beats from-scratch training on small data.** The 110K-param CNN was
   not significantly better than the 6-param LR baseline (p = 0.2494). Frozen MobileNetV2
   beat both (p < 0.001).

2. **The three-way ensemble is the best model.** 94.46% accuracy / 99.29% recall / 0.985 AUC,
   significantly better than every individual (p < 0.001). Misses only 3 of 420 PD cases.

3. **Class-balancing oversampling is essential.** The standard recipe (class weights +
   BatchNorm + L2 + augmentation) collapsed v1-v3 to majority-class prediction. Pure
   oversampling fixed it.

4. **Grad-CAM reveals different attention strategies.** CNN: sharp stroke focus (89.85%).
   MobileNetV2: diffuse (32.19%). The diversity is real and explains the ensemble's gain.

---

## Limitations

- **Small sample** — 632 images / 158 patients; multi-site cohorts would tighten CIs
- **Static images only** — no pen speed/pressure (the strongest discriminative signal)
- **Essential-tremor confound** — cannot distinguish PD from ET
- **Grad-CAM is post-hoc** — shows where the model looks, not what it uses

---

## Future Work

- Larger multi-site datasets
- Fine-tune MobileNetV2 base (selective unfreezing)
- Temporal information (pen speed/pressure, 1D-CNN/BiGRU)
- Live drawing canvas (touchscreen)
- Multi-modal screening (spiral + meander + voice)

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.10+ |
| Deep learning | TensorFlow / Keras |
| Classical ML | scikit-learn |
| Image processing | OpenCV, Pillow |
| Statistics | SciPy |
| Explainability | Grad-CAM |
| Web demo | Streamlit |
| Training | Google Colab (GPU) |

---

## Repository Structure

```
parkinsons-spiral-drawing-screening-aid/
├── src/
│   ├── data_loader.py       dataset loading + patient-level CV splits
│   ├── features.py          5 handcrafted geometric feature extractors
│   ├── model.py             CNN v4 + MobileNetV2 architecture builders
│   ├── train.py             training with 5-fold patient-level CV
│   ├── evaluate.py          McNemar tests, bootstrap CIs, ROC
│   ├── gradcam.py           Grad-CAM heatmaps + stroke correlations
│   └── plot_roc.py          ROC curve plotting
├── app/
│   └── streamlit_app.py     dual-page web demo
├── data/
│   ├── raw/Merged/          632 spiral images (not committed)
│   └── processed/           features, OOF predictions, weights
├── docs/images/             figures embedded in this README
├── notebooks/
│   └── eda.py               exploratory data analysis
├── reports/
│   ├── gradcam/             heatmap grids, scatter plots, correlations
│   └── report/              full MCA report (PDF/LaTeX) + presentations
├── requirements.txt
└── LICENSE
```

---

## Installation & Usage

```bash
git clone https://github.com/Neeraj10687/parkinsons-spiral-drawing-screening-aid.git
cd parkinsons-spiral-drawing-screening-aid

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Reproduce the pipeline
python -m src.train             # 5-fold patient-level CV, all three models
python -m src.evaluate          # OOF metrics, bootstrap CIs, McNemar, ROC
python -m src.gradcam           # Grad-CAM heatmaps + attention analysis

# Launch the demo
streamlit run app/streamlit_app.py
```

---

## References

1. Honorio, J. et al. (2021). *On the Pitfalls of Analyzing Individual Differences in fMRI.* NeurIPS Workshop. [PMC8604922](https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922)
2. (2025). *Finger Drawing on Smartphone Screens Enables Early Parkinson's Disease Detection.* [PMC12258557](https://pmc.ncbi.nlm.nih.gov/articles/PMC12258557)
3. Pragadeeswaran, S., Kannimuthu, S. (2024). *A Review on Parkinson's Disease Detection Using Spiral Drawings.* Biomedical Signal Processing and Control, 96.
4. Zham, P. et al. (2017). *Efficacy of Guided Spiral Drawing in the Classification of Parkinson's Disease.* IEEE TNSRE, 25(8).
5. Pereira, C.R. et al. (2016). *A Step Towards the Automated Diagnosis of Parkinson's Disease.* Pattern Recognition, 106.
6. Pereira, C.R. et al. (2018). *Deep-Learning-Aided Diagnosis of Parkinson's Disease.* IEEE TBME, 65(7).
7. Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR.
8. Selvaraju, R.R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks.* ICCV.

---

## Acknowledgements

- **Project guide:** Prof. Vaheetha Salam, Department of Computer Applications, TKMCE
- **Head of Department:** Prof. Natheera Beevi M
- **Data:** the developers of the NewHandPD and HandPD datasets (Pereira et al.)
- **Open-source community:** TensorFlow, scikit-learn, OpenCV, Streamlit

---

## License

MIT License — see [LICENSE](LICENSE).

---

<div align="center">

*Submitted in partial fulfillment of the requirements for the degree of*
**Master of Computer Applications** — APJ Abdul Kalam Technological University — October 2026

**Educational screening tool — not a medical device.**

</div>
