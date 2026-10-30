<div align="center">

# 🌀 Parkinson's Spiral Drawing Screening Aid

**CNN & Transfer-Learning-Based Screening of Hand-Drawn Spirals — with Honest, Patient-Level Evaluation**

*Master of Computer Applications (MCA) Mini-Project Report*

**Neeraj N** · Reg. No: TKM25MCA-2042
Department of Computer Applications, TKM College of Engineering, Kollam
Affiliated to APJ Abdul Kalam Technological University · October 2026

*Under the guidance of* **Prof. Vaheetha Salam** (Internal Supervisor)

[![Project](https://img.shields.io/badge/Project-MCA%20Mini--Project-blue)]()
[![Dataset](https://img.shields.io/badge/Dataset-NewHandPD%20%2B%20HandPD-orange)]()
[![Models](https://img.shields.io/badge/Models-LR%20·%20CNN%20·%20MobileNetV2%20·%20Ensemble-green)]()
[![Best Accuracy](https://img.shields.io/badge/Ensemble%20Accuracy-94.46%25-brightgreen)]()
[![Recall](https://img.shields.io/badge/Recall-99.29%25-red)]()
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> ⚠️ **Disclaimer:** This is a **screening aid**, not a diagnostic device. It flags
> spirals for clinical follow-up — it cannot diagnose Parkinson's disease and cannot
> distinguish it from essential tremor or other movement disorders.

</div>

---

## 📖 Table of Contents

1. [Abstract](#-abstract)
2. [The Problem: Why "98% Accuracy" Is Misleading](#-the-problem-why-98-accuracy-is-misleading)
3. [Objectives](#-objectives)
4. [System Architecture](#-system-architecture)
5. [Dataset](#-dataset)
6. [Methodology](#-methodology)
   - [Preprocessing](#preprocessing)
   - [Handcrafted Geometric Features](#handcrafted-geometric-features)
   - [Model Architectures](#model-architectures)
   - [Training Protocol](#training-protocol)
   - [Ensemble Method](#ensemble-method)
   - [Evaluation Metrics](#evaluation-metrics)
7. [Results](#-results)
   - [Performance Comparison](#performance-comparison)
   - [Confusion Matrices](#confusion-matrices)
   - [Statistical Significance (McNemar's Test)](#statistical-significance-mcnemars-test)
   - [ROC Curves](#roc-curves)
8. [Grad-CAM Explainability](#-grad-cam-explainability)
9. [Streamlit Web Application](#-streamlit-web-application)
10. [Key Findings](#-key-findings)
11. [Limitations](#-limitations)
12. [Future Work](#-future-work)
13. [Tech Stack](#-tech-stack)
14. [Repository Structure](#-repository-structure)
15. [Installation & Usage](#-installation--usage)
16. [Report & Presentation Artifacts](#-report--presentation-artifacts)
17. [Citation](#-citation)
18. [References](#-references)
19. [Acknowledgements](#-acknowledgements)
20. [License](#-license)

---

## 📝 Abstract

Parkinson's disease (PD) is a progressive neurodegenerative disorder that affects over
**ten million people worldwide**. Early motor symptoms — including bradykinesia and
micrographia — often manifest as visible distortions in hand-drawn spirals, which makes
spiral-drawing analysis an attractive low-cost screening signal. Most published spiral-PD
classifiers report accuracies near 98%, but those numbers are typically computed on
**image-level splits** of small datasets where the same patient appears in both training
and test sets. Recent leakage-aware studies show that subject-level splitting can deflate
such numbers by **thirty to fifty percentage points**.

This project builds an **honest, subject-independent screening aid** and quantifies what
real performance looks like under strict patient-level cross-validation:

- Merges **NewHandPD + HandPD** → **632 images from 158 unique patients** (420 PD, 212 healthy), with dataset-prefixed patient IDs to prevent collisions.
- Evaluates everything with **5-fold `StratifiedGroupKFold`** CV (patient-level, zero overlap verified per fold).
- Implements and compares **four classifiers**: a logistic-regression baseline on five
  handcrafted geometric features, a three-block from-scratch CNN (~110K params), a
  frozen-Base **MobileNetV2** transfer-learning model, and a **three-way probability-averaging ensemble**.
- Reports **bootstrap 95% confidence intervals** (2,000 resamples) and pairwise
  **McNemar significance tests**, plus a quantitative **Grad-CAM** plausibility check.

**Headline result:** the ensemble achieves **94.46% accuracy**, **99.29% recall**
(missing only 3 of 420 PD cases), and **0.985 AUC** — significantly better than every
individual model (p < 0.001 in all pairwise tests). The system is packaged as a dual-page
**Streamlit** web application.

---

## 🔍 The Problem: Why "98% Accuracy" Is Misleading

The most-replicated spiral-PD result in the literature is ~98% accuracy on the Zham/Kaggle
dataset. That figure is computed on a test set of 20–30 images from ~31 unique humans,
using a pre-split that is **not documented as subject-independent**. When the same data is
re-split at the patient level — so no patient appears in both train and test — accuracy
typically drops by 30–55 percentage points (Honorio et al., 2021).

Three gaps in the literature motivate this project:

| # | Gap | How this project addresses it |
|---|-----|-------------------------------|
| 1 | Published accuracies use image-level splits and overstate real-world performance | Strict 5-fold **patient-level** `StratifiedGroupKFold`; zero patient overlap asserted for every fold |
| 2 | Rare comparisons of handcrafted vs. from-scratch CNN vs. transfer learning on the *same* split | All four models evaluated on identical pooled out-of-fold predictions |
| 3 | Significance testing and confidence intervals are uncommon | Bootstrap 95% CIs (2,000 resamples) + exact McNemar tests on all six pairwise comparisons |

Under this honest protocol: LR baseline = **78.80%**, from-scratch CNN = **81.49%**
(*not* significantly better than LR, p = 0.249), MobileNetV2 = **89.40%**
(p < 0.001), ensemble = **94.46%**.

---

## 🎯 Objectives

1. **Merge datasets** — Combine NewHandPD and HandPD into a single labelled corpus of 632 images from 158 unique patients, with prefixed patient IDs to prevent cross-dataset collisions.
2. **Handcrafted baseline** — Implement five geometric features (radius deviation, stroke smoothness, stroke entropy, intersection count, mean squared displacement) + logistic regression.
3. **From-scratch CNN** — Design and train a three-block CNN with class-balancing oversampling under patient-level CV.
4. **Transfer learning** — Implement MobileNetV2 with a frozen ImageNet-pretrained base and a small trainable head.
5. **Ensemble** — Construct a three-way probability-averaging ensemble and evaluate it against each individual model.
6. **Statistical rigour** — McNemar's test for every pairwise comparison; bootstrap 95% CIs on all metrics.
7. **Explainability** — Grad-CAM plausibility check: does each network attend to the spiral stroke? Correlate attention with handcrafted features.
8. **Demo** — Package the system as a dual-page Streamlit web app usable by non-technical (including elderly) users.

**Scope constraints:** static spiral images only (no pen pressure/speed); screening aid,
not a diagnostic device; no augmentation beyond oversampling; upload-only demo (mouse-drawn
spirals are out-of-distribution vs. tablet-captured training data).

---

## 🏗️ System Architecture

![System Architecture](docs/images/fig3_1_system_architecture.png)

*Overall architecture of the proposed spiral-drawing screening aid. **Blue** boxes: data
preparation pipeline; **green** boxes: the three parallel model branches (handcrafted-feature
logistic regression, from-scratch CNN, MobileNetV2 transfer learning); **purple**: the
three-way probability-averaging ensemble; **orange**: statistical evaluation and the
Streamlit demo application.*

---

## 🗄️ Dataset

Two public spiral-drawing datasets are merged into one corpus:

| Property | Value |
|----------|-------|
| Sources | **NewHandPD** (Pereira et al., 2018) + **HandPD** (Pereira et al., 2016) |
| Total images | **632** spiral images |
| Unique patients | **158** |
| Parkinson's | **420 images** from 105 patients (66.5%) |
| Healthy | **212 images** from 53 patients (33.5%) |
| ID scheme | Patient IDs prefixed `N` (NewHandPD) / `O` (HandPD) — e.g. `N42` ≠ `O42` |
| Storage | `data/raw/Merged/PatientSpiral/` (420 files) and `data/raw/Merged/HealthySpiral/` (212 files) |

**Patient-level cross-validation:** 5-fold `StratifiedGroupKFold` grouped by patient ID.
Every patient's images appear in exactly one test fold; the train/test patient-set
intersection is explicitly asserted empty for all five folds at the start of every run.
The stratification keeps each fold's test set at ≈66.5% PD / 33.5% healthy.

---

## 🔬 Methodology

### Preprocessing

Three deterministic steps before any model sees an image:

1. Convert to **grayscale** (if needed).
2. Resize to **256 × 256** with area interpolation (preserves dark stroke on light background without aliasing).
3. Normalise pixels to **[0, 1]** (divide by 255).

No rotation/flip/noise augmentation is used (it amplified majority-class collapse in
earlier experiments); class balancing is handled by oversampling instead. For the
MobileNetV2 branch, the single channel is replicated to 3 channels ("gray-RGB") via
`numpy.repeat`, and a `Resizing` layer maps 256→224 internally at inference.

### Handcrafted Geometric Features

All five features are computed on a binarised (threshold 0.5) and **skeletonised**
(Zhang–Suen thinning) version of the stroke:

| Feature | Definition | Higher value means… |
|---------|-----------|---------------------|
| **Radius Deviation** | Coefficient of variation of residuals between actual radius and a least-squares-fitted Archimedean model r(θ)=a+bθ | More deviation from the ideal spiral shape |
| **Stroke Smoothness** | Mean magnitude of the discrete second derivative p<sub>i+1</sub>−2p<sub>i</sub>+p<sub>i−1</sub>, normalised by mean pairwise point distance | Jerkier stroke |
| **Stroke Entropy** | Normalised Shannon entropy of the tangent-direction histogram (36 angular bins over [0,2π)) | More random stroke directions |
| **Intersection Count** | Number of self-crossings, detected as skeleton branch points (>2 neighbours) via OpenCV contour/component analysis | More chaotic spiral |
| **Mean Squared Displacement** | Mean squared distance of stroke points from the centroid, normalised by image area (*lower* ⇒ smaller spiral) | Larger spiral (small spirals ↔ micrographia) |

### Model Architectures

**1) Logistic Regression baseline** — five standardised handcrafted features
(`StandardScaler` fitted per training fold only), `class_weight='balanced'`,
`max_iter=1000`, seed 42. Six parameters total.

**2) CNN v4 — three-block from-scratch network (~110K params):**

| Layer | Filter / Unit count | Output shape | Parameters |
|-------|--------------------|--------------|------------|
| Input | — | 256×256×1 | 0 |
| Conv2D + ReLU | 32 filters, 3×3 | 256×256×32 | 320 |
| MaxPooling2D + Dropout(0.25) | 2×2 | 128×128×32 | 0 |
| Conv2D + ReLU | 64 filters, 3×3 | 128×128×64 | 18,496 |
| MaxPooling2D + Dropout(0.25) | 2×2 | 64×64×64 | 0 |
| Conv2D + ReLU | 128 filters, 3×3 | 64×64×128 | 73,856 |
| MaxPooling2D | 2×2 | 32×32×128 | 0 |
| GlobalAvgPooling2D | — | 128 | 0 |
| Dense + ReLU | 64 units | 64 | 8,256 |
| Dropout(0.4) → Dense + Sigmoid | 1 unit | 1 | 65 |
| **Total** | | | **≈101K** |

> **Design note:** BatchNorm and L2 regularisation are *deliberately omitted*. Earlier
> versions (v1–v3) using class weights + BatchNorm + L2 + augmentation **collapsed** to
> predicting the majority class (~66% accuracy, 100% recall, 0% specificity). Version 4
> fixes this by relying solely on oversampling.

**3) MobileNetV2 transfer learning** — frozen ImageNet-pretrained base (~3.5M params,
17 inverted-residual bottleneck blocks, `include_top=False`, `base.trainable=False`) +
custom head: GlobalAveragePooling2D (8×8×1280 → 1280) → Dense(64, ReLU) → Dropout(0.4)
→ Dense(1, sigmoid). Only **~8K trainable parameters**.

### Training Protocol

| Hyperparameter | LR Baseline | CNN v4 | MobileNetV2 |
|----------------|-------------|--------|-------------|
| Optimiser | — | Adam | Adam |
| Learning rate | — | 1e-4 | 1e-4 |
| Batch size | — | 16 | 16 |
| Epochs | — | 60 | 40 |
| Validation split | — | 15% | 15% |
| Class balancing | `class_weight='balanced'` | **oversampling** | **oversampling** |
| Loss | Log-loss | Binary cross-entropy | Binary cross-entropy |
| Regularisation | L2 (default) | None | None (frozen base) |

**Class-balancing oversampling** is the single most important design decision: within
each fold's *training* set only, healthy images are duplicated with replacement until
healthy = PD (50/50). The original un-oversampled test set is used for prediction, so
per-fold metrics reflect the natural class distribution.

### Ensemble Method

Plain arithmetic probability averaging — no weights, no stacking, zero tunable
hyperparameters:

```
P_ensemble = (P_LR + P_CNN + P_MobileNetV2) / 3        threshold: 0.5
```

The three models read fundamentally different signals (geometric features, learned
from-scratch pixel filters, ImageNet-pretrained filters), so their errors are
uncorrelated — averaging cancels the noise. On 632 images, any meta-learner would risk
overfitting a ~100-image held-out set; plain averaging cannot.

### Evaluation Metrics

- **Pooled out-of-fold (OOF) predictions** — one prediction per image from the fold in which it was held out.
- **Five metrics:** accuracy, precision, recall (sensitivity), F1, AUC.
- **Bootstrap 95% CIs** — percentile method, 2,000 resamples at image level.
- **Exact McNemar test** — Binomial(b+c, 0.5) on discordant pairs, α = 0.05.
- **ROC curves** — all four models on one graph; ensemble drawn dashed.

---

## 📊 Results

### Performance Comparison

Pooled OOF performance on **632 images from 158 patients**, patient-level 5-fold CV:

| Model | Accuracy (%) | Recall (%) | Precision (%) | F1 | AUC |
|-------|:-----------:|:----------:|:-------------:|:----:|:------:|
| LR Baseline | 78.80 | 80.24 | 86.86 | 0.8342 | 0.8539 |
| CNN v4 | 81.49 | 97.86 | 79.19 | 0.8754 | 0.8580 |
| MobileNetV2 | 89.40 | 93.57 | 90.76 | 0.9215 | 0.9590 |
| ⭐ **Ensemble** | **94.46** | **99.29** | **92.87** | **0.9597** | **0.9852** |

95% bootstrap CIs on accuracy — the ensemble's interval does not overlap any individual
model's:

| Model | Accuracy 95% CI |
|-------|-----------------|
| LR Baseline | [0.7547, 0.8196] |
| CNN v4 | [0.7832, 0.8434] |
| MobileNetV2 | [0.8703, 0.9177] |
| **Ensemble** | **[0.9256, 0.9620]** |

### Confusion Matrices

Pooled OOF confusion matrices (632 images: 420 PD, 212 healthy):

| Model | TN | FP | FN | TP | Accuracy (%) | Recall (%) |
|-------|:--:|:--:|:--:|:--:|:-----------:|:----------:|
| LR Baseline | 161 | 51 | 83 | 337 | 78.80 | 80.24 |
| CNN v4 | 104 | 108 | 9 | 411 | 81.49 | 97.86 |
| MobileNetV2 | 172 | 40 | 27 | 393 | 89.40 | 93.57 |
| ⭐ **Ensemble** | **180** | **32** | **3** | **417** | **94.46** | **99.29** |

Reading the operating characteristics:

- **LR** has a balanced error profile (83 FN / 51 FP) — the difficulty floor.
- **CNN** chases sensitivity: only 9 missed PD cases but 108 false alarms (~half of all
  healthy images flagged) — the signature of oversample-trained high-recall behaviour.
- **MobileNetV2** balances errors (27 FN / 40 FP).
- **Ensemble** inherits the CNN's sensitivity (FN = 3 — misses only 3 of 420 PD cases)
  while cutting false positives below *every* individual model (FP = 32).

### Statistical Significance (McNemar's Test)

Pairwise exact McNemar tests on OOF predictions (b = A right/B wrong; c = A wrong/B right):

| Model A | Model B | b | c | p-value | Significant? |
|---------|---------|:-:|:-:|:-------:|:------------:|
| LR Baseline | CNN v4 | 88 | 105 | 0.2494 | ❌ No |
| LR Baseline | MobileNetV2 | 51 | 118 | < 0.001 | ✅ Yes |
| LR Baseline | Ensemble | 13 | 112 | < 0.001 | ✅ Yes |
| CNN v4 | MobileNetV2 | 29 | 79 | 2×10⁻⁶ | ✅ Yes |
| CNN v4 | Ensemble | 8 | 90 | < 0.001 | ✅ Yes |
| MobileNetV2 | Ensemble | 15 | 47 | 5.8×10⁻⁵ | ✅ Yes |

Two takeaways: **(1)** the from-scratch CNN is *not* significantly better than the 6-parameter
LR baseline despite ~17,000× more parameters — direct empirical motivation for transfer
learning on small data. **(2)** The ensemble's edge over MobileNetV2 alone (p = 5.8×10⁻⁵)
is a real effect from cancelling uncorrelated errors, not sampling noise.

### ROC Curves

![ROC Curves](docs/images/fig4_1_roc_curves.png)

*Receiver operating characteristic curves for the four models. The ensemble (dashed purple)
dominates all individual models across the entire false-positive range. LR and CNN curves
are nearly identical (AUC ≈ 0.855), consistent with the McNemar test failing to separate
them; MobileNetV2 sits clearly above both (AUC = 0.959).*

---

## 🔥 Grad-CAM Explainability

A quantitative plausibility check on the full 632-image corpus verifies *where* each
network looks. For each image, a **stroke attention ratio** is computed:

```
stroke_attention_ratio = mean_stroke(H) / (mean_stroke(H) + mean_background(H))
```

where H is the ReLU'd, resized Grad-CAM heatmap and the stroke mask is the thresholded
image dilated by 3 px. Ratio > 0.5 ⇒ model focuses on the stroke; < 0.5 ⇒ red flag for
shortcut learning. Target layers: `conv3` (32×32×128) for CNN v4, `Conv_1` (8×8×1280)
for MobileNetV2.

| Metric | CNN v4 | MobileNetV2 |
|--------|:------:|:-----------:|
| Stroke attention ratio (mean) | **0.8985** | **0.3219** |
| Pearson r vs `radius_deviation` | −0.1498 | −0.1513 |
| p-value | 0.0002 | 0.0001 |
| Sample size | 632 | 632 |

### Heatmaps — CNN v4

![CNN Grad-CAM Heatmaps](docs/images/fig4_2_gradcam_cnn_heatmaps.png)

*Grad-CAM heatmaps for CNN v4 on 12 sample images. Top row: correctly classified PD cases
(p = 0.65–0.81). Middle row: correctly classified healthy cases (p = 0.01–0.26). Bottom
row: misclassified healthy-as-PD cases (p = 0.62–0.81). Red-yellow = high attention. The
model focuses sharply on the spiral stroke — 89.85% of activation inside the stroke mask,
a 5.78× concentration over the stroke's 15.55% area share.*

### Heatmaps — MobileNetV2

![MobileNetV2 Grad-CAM Heatmaps](docs/images/fig4_3_gradcam_mobilenet_heatmaps.png)

*Grad-CAM heatmaps for MobileNetV2 on 12 sample images (rows as above; PD probabilities
0.57–1.00, healthy 0.00–0.06, misclassified 0.51–0.77). The attention pattern is markedly
more diffuse, with significant activation in the background around the spiral — consistent
with ImageNet-pretrained edge/texture/spatial-frequency features.*

### Attention vs. Irregularity (Scatter Plots)

![CNN Scatter](docs/images/fig4_4_scatter_cnn.png)
![MobileNetV2 Scatter](docs/images/fig4_5_scatter_mobilenet.png)

*Stroke attention ratio vs `radius_deviation` for all 632 images (red = PD, green =
healthy; grey dashed = linear fit). CNN v4 (left): weak negative correlation
(r = −0.1498, p = 0.0002), points tightly clustered near 0.85–0.92. MobileNetV2 (right):
similarly weak correlation (r = −0.1513, p = 0.0001) but ratios spread across 0–0.7,
confirming its diffuse attention.*

**Interpretation.** Both networks show a small but statistically significant *negative*
correlation between stroke attention and spiral irregularity — as spirals get more
irregular, a fraction of attention shifts off-stroke (perhaps to overshoots or premature
termination relative to the expected Archimedean envelope). MobileNetV2's sub-0.5 ratio
is **not** a shortcut in the pejorative sense: its higher accuracy on the same images
proves the diffuse pattern is genuinely discriminative. The contrast in attention
strategies explains *why* the ensemble works — its diversity is methodological, not noise.

*(Additional raw outputs: [`reports/gradcam/stroke_correlations_cnn.txt`](reports/gradcam/stroke_correlations_cnn.txt)
and [`stroke_correlations_mobilenet.txt`](reports/gradcam/stroke_correlations_mobilenet.txt)
also correlate attention with the other four handcrafted features.)*

---

## 🖥️ Streamlit Web Application

The trained system ships as a **dual-page Streamlit app** (~1,200 lines of Python) with a
dark/light theme toggle persisted via session state.

### Screening Demo page

![Screening Demo](docs/images/fig5_2_streamlit_screening_demo.png)

*The Screening Demo page: a spiral image (left), the ensemble verdict with a green
"NO PARKINSON'S DETECTED" banner (right), and the three individual model predictions
below. Users upload a PNG/JPG or pick a random dataset sample; the app shows per-model
probabilities, predicted labels, the ensemble verdict, and the five handcrafted feature
values with their dataset percentile ranks. Designed for elderly users: large fonts,
large touch targets, plain-language labels, and a clear "educational screening tool, not
a medical device" disclaimer.*

### Model Details page

![Model Details](docs/images/fig5_1_streamlit_model_details.png)

*The Model Details page: the four-model performance comparison table (accuracy, recall,
precision, F1, AUC with 95% bootstrap CIs), four confusion matrices (ensemble row
highlighted as recommended), the six-pair McNemar significance table, and expandable
architecture descriptions — laid out for projector-friendly viva-voce viewing.*

Implementation notes: `@st.cache_resource` loads models once per session;
`@st.cache_data` caches feature reference statistics; theming via runtime-injected CSS
variables with neomorphic dual-box-shadow cards.

Run it locally:

```bash
streamlit run app/streamlit_app.py
```

---

## 💡 Key Findings

1. **Transfer learning beats from-scratch training on small data.** The 110K-param CNN (81.49%) was *not* significantly better than the 6-param LR baseline (78.80%, p = 0.2494), while frozen MobileNetV2 (89.40%, AUC 0.959) beat both (p < 0.001). 632 images cannot support from-scratch feature learning; importing ImageNet features can.
2. **The three-way ensemble is the best model.** 94.46% accuracy / 99.29% recall / 0.985 AUC, significantly better than every constituent (p < 0.001; even vs. MobileNetV2 alone at p = 5.8×10⁻⁵). It misses only 3 of 420 PD cases while keeping false alarms at 32/212 — the mechanism is cancellation of uncorrelated errors across three genuinely different signal pathways.
3. **Class-balancing oversampling is essential here.** The standard recipe (class weights + BatchNorm + L2 + augmentation) collapsed v1–v3 CNNs to majority-class prediction (66% acc, 100% recall, 0% spec). Abandoning all four ingredients for pure oversampling fixed it.
4. **Grad-CAM reveals different attention strategies.** CNN: sharp stroke focus (89.85% on-stroke). MobileNetV2: diffuse (32.19%). Both correlate significantly (negatively) with radius deviation. The diversity is real and explains the ensemble's gain.
5. **Honest evaluation matters.** Under patient-level CV, "real" performance lands far below the literature's leakage-inflated 98% — yet with transfer learning + ensembling it still reaches clinically meaningful screening territory (99.29% recall).

---

## ⚠️ Limitations

- **Small sample size** — 632 images / 158 patients; bootstrap CIs span several points even for the ensemble. Multi-site cohorts of thousands would be needed to tighten them and test generalisation.
- **Static images only** — discards pen speed/pressure/temporal dynamics that the smart-pen literature identifies as the primary discriminative signal; this screens for *geometric consequences* of PD, not the dynamic motor symptoms themselves.
- **Essential-tremor confound** — cannot distinguish PD from ET or other movement disorders with overlapping spiral pathology; every positive must be followed up by a neurologist.
- **Grad-CAM interpretation** — a post-hoc plausibility check, not a causal explanation: it shows where the model looks, not what it uses.

---

## 🔭 Future Work

- **Larger, multi-site datasets** — tighten CIs, test cross-site/demographic generalisation, enable subgroup analyses (severity, age, medication state).
- **Fine-tune MobileNetV2** — selectively unfreeze top bottleneck blocks at very low learning rate (mindful of the BatchNorm instability observed in the CNN branch).
- **Temporal information** — fuse the static classifier with a 1D-CNN/BiGRU on stroke trajectories (cf. smartphone finger-drawing work, PMC12258557).
- **Live drawing canvas** — touchscreen-aware capture matched to the tablet pipeline (mouse input remains deliberately excluded as OOD).
- **Multi-modal screening** — add meander drawings, sentence writing, finger tapping, voice recording for robustness against task-specific confounds.

---

## 🧰 Tech Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.10+ |
| Deep learning | TensorFlow / Keras (CNN v4, MobileNetV2) |
| Classical ML | scikit-learn (`StratifiedGroupKFold`, `LogisticRegression`, `StandardScaler`) |
| Image processing | OpenCV, Pillow (thresholding, Zhang–Suen skeletonisation, morphology) |
| Statistics | SciPy (exact McNemar), custom bootstrap (2,000 resamples) |
| Explainability | tf-keras-vis (Grad-CAM) |
| Visualisation | Matplotlib / Seaborn (ROC, heatmaps, scatter) |
| Web demo | Streamlit (dual-page, dark/light theme) |
| Training environment | Google Colab (free GPU) |

Full pinned list: [`requirements.txt`](requirements.txt).

---

## 📁 Repository Structure

```
parkinsons-spiral-drawing-screening-aid/
├── README.md                      ← you are here
├── LICENSE                        ← MIT
├── requirements.txt               ← Python dependencies
│
├── src/
│   ├── data_loader.py             ← dataset loading + patient-level CV splits
│   ├── features.py                ← 5 handcrafted geometric feature extractors
│   ├── model.py                   ← CNN v4 + MobileNetV2 architecture builders
│   ├── train.py                   ← LR + CNN + MobileNetV2 training with 5-fold CV
│   ├── evaluate.py                ← McNemar tests, bootstrap CIs, pooled OOF metrics
│   ├── gradcam.py                 ← Grad-CAM heatmaps + stroke-attention correlations
│   └── plot_roc.py                ← ROC curve plotting
│
├── app/
│   └── streamlit_app.py           ← dual-page web demo (4 models, dark/light theme)
│
├── data/
│   ├── raw/Merged/
│   │   ├── PatientSpiral/         ← 420 PD spiral images
│   │   └── HealthySpiral/         ← 212 healthy spiral images
│   └── processed/                 ← features, OOF predictions/probabilities,
│                                    model weights, ROC figures, evaluation_results.txt
│
├── notebooks/
│   └── eda.py                     ← exploratory data analysis (9 sections)
│
├── reports/
│   ├── gradcam/                   ← heatmap grids, scatter plots, correlation logs
│   └── report/                    ← full MCA report (PDF/LaTeX) + presentations
│
├── docs/
│   └── images/                    ← figures embedded in this README
│
└── tests/                         ← unit tests
```

---

## 🚀 Installation & Usage

```bash
# 1. Clone
git clone https://github.com/[your-username]/parkinsons-spiral-drawing-screening-aid.git
cd parkinsons-spiral-drawing-screening-aid

# 2. Virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac  (Windows: venv\Scripts\activate)

# 3. Dependencies
pip install -r requirements.txt

# 4. Data — the merged NewHandPD + HandPD corpus lives in data/raw/Merged/
#    (source datasets: NewHandPD — Pereira et al., 2018; HandPD — Pereira et al., 2016)

# 5. Reproduce the pipeline
python -m src.train              # 5-fold patient-level CV, all three models
python -m src.evaluate           # pooled OOF metrics, bootstrap CIs, McNemar, ROC
python -m src.gradcam            # Grad-CAM heatmaps + stroke-attention analysis

# 6. Launch the demo
streamlit run app/streamlit_app.py
```

Pre-computed artefacts (OOF predictions, weights, metrics) are included under
`data/processed/` so reviewers can inspect results without retraining.

---

## 📚 Report & Presentation Artifacts

Everything in [`reports/report/`](reports/report/) — generated from the submitted MCA report:

| Artifact | Description |
|----------|-------------|
| [`mca_report_Neeraj_N.pdf`](reports/report/mca_report_Neeraj_N.pdf) | **Full 66-page MCA project report** (primary source for this README) |
| `mca_report_main-final.pdf`, `v3mca_report_main_final.pdf` | Other report revisions |
| `main.tex` + chapter `.tex` files | LaTeX source of the report |
| [`Parkinsons_Final_Presentation_v3.pptx`](reports/report/Parkinsons_Final_Presentation_v3.pptx) | Final viva presentation (13 slides) |
| `Parkinsons_Final_Presentation.pptx` / `_v2.pptx` | Earlier presentation drafts |
| `CNN_v4_Crash_Course.pdf`, `LR_MobileNetV2_Crash_Course.pdf`, `Parkinsons_Crash_Course.pdf` | Supplementary crash-course primers |
| `Evaluation_Figures_Explained.pdf` | Walk-through of every evaluation figure |
| `LR_Baseline_Detailed_Report.pdf` | Detailed logistic-regression baseline analysis |
| [`reports/gradcam/`](reports/gradcam/) | Raw Grad-CAM outputs: heatmap grids, scatter plots, correlation tables, full run log |

---

## 📖 Citation

If you reference this project, please cite the report and the underlying datasets:

```bibtex
@misc{parkinsons_spiral_screening_2026,
  title        = {Parkinson's Spiral Drawing Screening Aid Using Convolutional
                  Neural Networks and Transfer Learning},
  author       = {Neeraj N},
  year         = {2026},
  howpublished = {\url{https://github.com/[your-username]/parkinsons-spiral-drawing-screening-aid}},
  note         = {MCA Mini-Project, TKM College of Engineering, Kollam;
                  affiliated to APJ Abdul Kalam Technological University}
}
```

---

## 📑 References

1. Honorio, J., Jaakkola, T., Samaras, D. (2021). *On the Pitfalls of Analyzing Individual Differences in fMRI: Subject-Level Correlation and Small-N Cross-Validation.* NeurIPS Workshop on Medical Imaging. [PMC8604922](https://pmc.ncbi.nlm.nih.gov/articles/PMC8604922)
2. (2025). *Finger Drawing on Smartphone Screens Enables Early Parkinson's Disease Detection Through Hybrid 1D-CNN and BiGRU Deep Learning Architecture.* [PMC12258557](https://pmc.ncbi.nlm.nih.gov/articles/PMC12258557)
3. Pragadeeswaran, S., Kannimuthu, S. (2024). *A Review on Parkinson's Disease Detection Using Spiral Drawings and Machine Learning Techniques.* Biomedical Signal Processing and Control, Vol. 96.
4. (2023). *Handcrafted Features for Spiral-Based Parkinson's Disease Detection: A Comparative Study.* PMC Research Article.
5. Singla, M., Bhat, S. (2024). *Explainability Techniques for Medical Image Analysis: A Review of Grad-CAM and Its Variants.* ACM Computing Surveys, 56(4).
6. Zham, P. et al. (2017). *Efficacy of Guided Spiral Drawing in the Classification of Parkinson's Disease.* IEEE TNSRE, 25(8), 1081–1088.
7. Pereira, C.R. et al. (2016). *A Step Towards the Automated Diagnosis of Parkinson's Disease: An Analysis of the HandPD Dataset.* Pattern Recognition, Vol. 106.
8. Pereira, C.R. et al. (2018). *Deep-Learning-Aided Computer-Aided Diagnosis of Parkinson's Disease Based on Dynamic Handwriting Sensor Data.* IEEE TBME, 65(7), 1612–1620. *(NewHandPD)*
9. Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR, 4510–4520.
10. Selvaraju, R.R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV, 618–626.

---

## 🙏 Acknowledgements

- **Project guide:** Prof. Vaheetha Salam, Department of Computer Applications, TKM College of Engineering, Kollam.
- **Head of Department:** Prof. Natheera Beevi M, and the Mini Project Coordinator, for facilities and suggestions.
- **Data:** the developers of the **NewHandPD** and **HandPD** datasets (Pereira et al.).
- **Open-source community:** TensorFlow, scikit-learn, OpenCV, tf-keras-vis, and Streamlit.
- Faculty and non-teaching staff of the Department of Computer Applications, TKMCE.

---

## 📄 License

MIT License — see [LICENSE](LICENSE).

---

<div align="center">

*Report submitted in partial fulfillment of the requirements for the degree of*
**Master of Computer Applications** · APJ Abdul Kalam Technological University · October 2026

**⚠️ Educational screening tool — not a medical device. Cannot diagnose Parkinson's disease.**

</div>
