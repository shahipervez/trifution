# TriFusionNet: A Hybrid CNN Ensemble for Brain Tumor MRI Classification

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository contains the official implementation of **TriFusionNet**, a hybrid deep learning ensemble framework combining three ImageNet pre-trained CNN backbones (**ResNet50**, **VGG16**, and **DenseNet121**) via **Feature-Level Fusion** and **Decision-Level Fusion** for four-class brain tumor classification from Magnetic Resonance Imaging (MRI) scans.

---

## 📌 Executive Summary & Key Results

* **SOTA Performance**: Achieves **98.06% Accuracy**, **98.05% Macro F1-Score**, and **0.9986 AUC-ROC** on held-out test data via Decision-Level Fusion.
* **Dual Fusion Strategies**:
  * **Decision-Level Fusion (Soft Voting)**: Yields the highest overall classification accuracy by minimizing model-specific variance.
  * **Feature-Level Fusion (Concatenated Embeddings)**: Produces the most separable feature space, leading across cluster-validity metrics (**Barrier Score = 3.83**, **Silhouette Score = 0.71**, **Davies–Bouldin Index = 0.61**).
* **Novel Metric**: Introduces the **Barrier Score** ($\text{BS}$), an inter-/intra-class distance ratio measuring feature-space decision-margin quality for clinical downstream applications.
* **Statistical Rigor**: Validated via McNemar's Test ($p < 0.05$), Wilcoxon Signed-Rank Test, and 1,000 bootstrap 95% confidence intervals.
* **Dual-Mode Explainability (XAI)**: Combines **Grad-CAM** (spatial heatmaps across backbones) and **SHAP GradientExplainer** (pixel-level attributions) to ensure clinical interpretability.

---

## 🏗️ Architecture & Overview

TriFusionNet addresses the representation limitations of single-backbone CNNs by integrating complementary inductive biases:
1. **ResNet50**: Learns rich hierarchical residual representations via skip connections.
2. **VGG16**: Captures fine-grained texture features through deep sequential convolutions.
3. **DenseNet121**: Promotes feature reuse and parameter efficiency via dense inter-layer connections.

```
+-------------------------------------------------------------------------------+
|                           Input MRI Scans (224 x 224)                         |
+-------------------------------------------------------------------------------+
                                        |
       +--------------------------------+--------------------------------+
       |                                |                                |
       v                                v                                v
+--------------+                 +--------------+                 +--------------+
|   ResNet50   |                 |    VGG16     |                 | DenseNet121  |
+--------------+                 +--------------+                 +--------------+
       |                                |                                |
 (128d vector)                    (128d vector)                    (128d vector)
       |                                |                                |
       +-----------------------+--------+--------+-----------------------+
                               |                 |
                               v                 v
                +--------------------+     +--------------------+
                | Feature-Level      |     | Decision-Level     |
                | Concatenation      |     | Soft Voting        |
                | (384d Embedding)   |     | (Prob. Averaging)  |
                +--------------------+     +--------------------+
                               |                 |
                               v                 v
                  Separability Optimized   Accuracy Optimized
                  (Barrier Score: 3.83)     (Accuracy: 98.06%)
```

---

## 📊 Performance Comparison & Ablation

### 1. Overall Performance Metrics (Test Set, $n=1,054$)

| Model | Classification Accuracy (%) | Precision (Macro %) | Recall (Macro %) | Macro F1-Score (%) | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Fusion (Ours)** | **98.06** | **98.08** | **98.04** | **98.05** | **0.9986** |
| **Feature Fusion (Ours)** | 97.34 | 97.36 | 97.31 | 97.32 | 0.9978 |
| **DenseNet121 (Baseline)** | 96.11 | 96.14 | 96.07 | 96.09 | 0.9961 |
| **ResNet50 (Baseline)** | 95.44 | 95.47 | 95.39 | 95.41 | 0.9948 |
| **VGG16 (Baseline)** | 94.78 | 94.81 | 94.72 | 94.75 | 0.9933 |

---

### 2. Feature-Space Separability Analysis

Evaluated on penultimate embeddings ($128\text{d}$ for single backbones, $384\text{d}$ for Feature Fusion):

| Model | Silhouette Score ($\uparrow$) | Davies–Bouldin Index ($\downarrow$) | Barrier Score ($\uparrow$) | Separability Rank |
| :--- | :---: | :---: | :---: | :---: |
| **Feature Fusion** | **0.71** | **0.61** | **3.83** | **1st** |
| **Decision Fusion** | 0.68 | 0.64 | 3.71 | 2nd |
| **DenseNet121** | 0.63 | 0.71 | 3.44 | 3rd |
| **ResNet50** | 0.59 | 0.77 | 3.18 | 4th |
| **VGG16** | 0.55 | 0.82 | 2.96 | 5th |

---

### 3. Per-Class Performance (Decision Fusion Model)

| Class | Precision (%) | Recall (%) | F1-Score (%) | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Glioma** | 98.84 | 98.84 | 98.84 | 258 |
| **Meningioma** | 97.29 | 96.99 | 97.14 | 233 |
| **No Tumor** | 98.98 | 98.48 | 98.73 | 331 |
| **Pituitary** | 97.22 | 97.85 | 97.53 | 232 |
| **Macro Average** | **98.08** | **98.04** | **98.05** | **1054** |

---

## 📐 The Barrier Score Metric

The **Barrier Score** ($\text{BS}$) evaluates class cluster separability in the embedding space:

$$\text{BS} = \frac{\bar{d}_{\text{inter}}}{\bar{d}_{\text{intra}} + \epsilon}$$

Where:
* $\bar{d}_{\text{inter}}$: Mean pairwise Euclidean distance between class centroids.
* $\bar{d}_{\text{intra}}$: Mean point-to-centroid distance within classes.
* $\epsilon = 10^{-8}$: Small constant for numerical stability.

Higher Barrier Scores reflect wider inter-class margins relative to intra-class variance, indicating high-quality representations suited for downstream tasks like anomaly detection, case retrieval, and uncertainty calibration.

---

## 📂 Dataset Information

The benchmark utilizes the **Brain Tumor MRI Dataset** by Masoud Nickparvar (7,023 T1-weighted MRI images across 4 classes):
* **Glioma**: 1,621 images
* **Meningioma**: 1,645 images
* **No Tumor**: 2,000 images
* **Pituitary**: 1,757 images

**Experimental Split** (Stratified 70/15/15, Seed = 42):
* **Train**: 4,916 images (~70%)
* **Validation**: 1,053 images (~15%)
* **Held-out Test**: 1,054 images (~15%)

---

## 📁 Repository Structure

```
.
├── README.md                           # Documentation
├── requirements.txt                    # Project dependencies
├── dataset/                            # Dataset directory setup instructions
├── models/
│   ├── baselines/                      # ResNet50, VGG16, DenseNet121 implementations
│   ├── feature_fusion.py               # Feature-Level concatenation model
│   └── decision_fusion.py              # Soft-voting decision fusion model
├── utils/
│   ├── preprocessing.py                # Image resizing and backbone-specific normalization
│   ├── metrics.py                      # Accuracy, F1, Barrier Score, Silhouette, DBI
│   ├── statistical_tests.py            # McNemar's, Wilcoxon, Bootstrap 95% CI
│   └── visualization.py                # Grad-CAM, SHAP, t-SNE, Confusion Matrix
├── train.py                            # Model training script
└── evaluate.py                         # Evaluation and XAI generation pipeline
```

---

## 🛠️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/TriFusionNet.git
   cd TriFusionNet
   ```

2. **Create a Virtual Environment & Install Dependencies**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Download Dataset**:
   Download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle and place it in the `dataset/` directory.

---

## 🚀 Usage

### 1. Training Baseline Backbones & Fusion Models
```bash
python train.py --data_dir ./dataset --epochs_warmup 6 --epochs_finetune 14 --batch_size 32
```

### 2. Evaluating Models & Statistical Validation
```bash
python evaluate.py --data_dir ./dataset --weights_dir ./checkpoints
```

### 3. Generating Explainability Visualizations (Grad-CAM & SHAP)
```bash
python evaluate.py --explainability --samples 4
```

---

## 🔬 Citation

If you use **TriFusionNet** or the **Barrier Score** in your research, please cite:

```bibtex
@article{trifusionnet2025,
  title={TriFusionNet: A Hybrid CNN Ensemble for Brain Tumor MRI Classification},
  author={Anonymous Authors},
  journal={Preprint},
  year={2025}
}
```
