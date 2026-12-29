# Privacy Audit of a Hospital Readmission Model

> **Auditing Membership Inference Vulnerabilities, Differential Privacy Defences, and Clinical Utility in Electronic Health Records (EHR)**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Opacus](https://img.shields.io/badge/Opacus-DP--SGD-orange.svg)](https://opacus.ai/)
[![ART](https://img.shields.io/badge/Adversarial_Robustness_Toolbox-MIA-purple.svg)](https://github.com/Trusted-AI/adversarial-robustness-toolbox)
[![Tests Passing](https://img.shields.io/badge/Tests-36%2F36%20Passed-brightgreen.svg)](verify_dashboard.py)

---

## 📌 Executive Summary

Machine learning models deployed in clinical environments often handle sensitive patient records. Even when protected by access controls, modern neural networks run the risk of **memorising training data**, making them vulnerable to **Membership Inference Attacks (MIA)** that can identify whether a specific patient's record was used to train the system.

This project delivers an end-to-end empirical privacy audit on a hospital readmission prediction task using the **Diabetes 130-US Hospitals (1999–2008)** EHR dataset. We evaluate vulnerability across:
- **Unregularised overfit baselines**
- **Heuristic defences** (Early stopping, L2 Weight Decay)
- **Provable defence** (Differentially Private Stochastic Gradient Descent — **DP-SGD**) across $\varepsilon \in \{0.5, 1, 2, 5, 10, 100\}$

We test these models using both black-box shadow models and state-of-the-art **Likelihood Ratio Attacks (LiRA)** with 32 shadow models per architecture. Furthermore, we provide a full-stack **interactive web dashboard** (`PrivacyAudit`) for clinical machine learning auditing.

---

## 🔬 Key Research Findings

| Model | Test ROC-AUC | LiRA Attack AUC | Caught @ 1% FPR | Guarantee Type | Primary Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Overfit Baseline (50 epochs)** | 0.542 | **0.639** | **7.4%** | None (Overfit) | Severe empirical leakage; memorises training data. |
| **Early-Stopped Baseline (6 epochs)** | 0.609 | 0.534 | 2.5% | Empirical Heuristic | Stops major leakage while recovering generalisation. |
| **Weight Decay ($\lambda = 0.01$)** | **0.621** | 0.520 | 1.5% | L2 Regularisation | Highest clinical utility, but lacks theoretical privacy bounds. |
| **DP-SGD ($\varepsilon = 1.0$)** | 0.582 | 0.502 | 1.5% | **Provable Rényi DP** | Collapses attack to random chance ($\approx 0.50$ AUC); provably safe. |
| **DP-SGD ($\varepsilon = 10.0$)** | 0.604 | 0.511 | 1.7% | **Provable Rényi DP** | Matches early stopping utility with mathematically bounded privacy. |
| **LiRA Null Check (Chance Baseline)** | *n/a* | **0.500** | **1.3%** | Reference Baseline | Demonstrates the empirical floor of the attack on unexposed models. |

### Major Insights
1. **Overfitting is the Engine of Leakage:** Generalisation gap directly correlates with attack success. Overfit models leak heavily, while early stopping and weight decay significantly mitigate empirical attack scores.
2. **Multi-Visit Vulnerability (Patient vs. Visit Leakage):** In EHR datasets where patients have multiple admissions, overfit models exhibit an alarming attack AUC of **0.804** on multi-visit patients (versus 0.583 for single-visit patients). DP-SGD successfully defends multi-visit patients down to **0.52**.
3. **The DP Probability Shift & Calibration Repair:** DP-SGD per-sample gradient clipping ($C = 1.0$) suppresses raw predicted probabilities to $\approx 1.4\%$ (true base rate is $11.1\%$). Post-processing logistic recalibration reduces the **Expected Calibration Error (ECE)** tenfold without degrading AUC or privacy.
4. **Clinical Operational Viability:** In a simulated clinical screening workflow triaging the top 20% highest-risk patients, calibrated DP-SGD models deliver a **$1.6\times$ to $1.8\times$ lift** over random triage, proving that privacy-preserving models remain clinically actionable.

---

## 📂 Repository Structure

```text
├── Dashboard/                    # Full-stack Interactive Privacy Audit Suite
│   ├── app.py                    # Flask API server
│   ├── audit.py                  # Live Black-Box & LiRA inference engine
│   └── static/
│       ├── index.html            # Tabbed responsive dashboard interface
│       ├── app.js                # Dynamic rendering, client routing, charts
│       ├── style.css             # Design system (dark/light mode, CSS tokens)
│       └── fonts/                # Self-hosted Geist typography (offline ready)
│
├── Notebooks/                    # Reproducible Jupyter Research Pipeline
│   ├── 01_preprocessing_v2.ipynb    # Strict patient-level train/test/shadow splits
│   ├── 02_train_v2.ipynb            # Baseline, Early-stopped, & DP-SGD model training
│   ├── 03_metrics_thresholds_v2.ipynb# ROC/PR AUC, ECE, & clinical screening metrics
│   ├── 04_mia_and_extras_v2.ipynb   # Black-box MIA & attribute inference attacks
│   ├── 05_lira_and_exposure_v2.ipynb# LiRA shadow models & exposed patient canary analysis
│   ├── 05b_lira_extend_v2.ipynb     # LiRA extension to DP-SGD and regularised models
│   ├── 06_extra_analyses_v2.ipynb   # Multi-visit forensics & clipping norm sweeps
│   └── 07_lira_null_check_v2.ipynb  # Empirical chance baseline validation
│
├── data/                         # Processed tabular EHR datasets
│   ├── target_train.csv          # Training split for target models (5,969 visits)
│   ├── target_test.csv           # Evaluation split (unseen patients)
│   ├── shadow_train.csv          # Attacker shadow training split
│   └── shadow_test.csv           # Attacker shadow evaluation split
│
├── models/                       # Model Weights & Checkpoints (5 seeds per model)
│   ├── final/                    # 40 core PyTorch models (.pt + metadata JSON)
│   ├── extra/                    # Weight decay regularised models (λ=0.001, 0.01, 0.1)
│   └── lira/                     # 32 shadow models per architecture for LiRA
│
├── results/                      # Precomputed Experimental Logs (CSV & JSON)
│   ├── multiseed_results.csv     # 5-seed metrics across all models
│   ├── lira_results.csv          # LiRA attack AUC and TPR@1% FPR
│   ├── regularised_baselines.csv # Weight decay evaluation tables
│   ├── calibration_after_adjustment.csv # ECE before and after logistic recalibration
│   ├── patient_level_attack.csv  # Multi-visit vs single-visit attack metrics
│   ├── threshold_results.csv     # Top 20% operational screening metrics
│   └── dp_accounting.csv         # Opacus Rényi DP budget tracking
│
├── src/                          # Shared Python Utilities
│   ├── model.py                  # PyTorch MLP architecture definition
│   └── check-files.py            # Integrity check script
│
├── verify_dashboard.py           # 36-test automated verification test suite
├── requirements.txt              # Python package dependencies
├── FinalReport.pdf               # Comprehensive final thesis document
└── Privacy Audit of a Hospital Readmission Model.pptx # Presentation slide deck
```

---

## 🖥️ The PrivacyAudit Dashboard

The web application is an interactive inspection tool designed for clinical AI safety reviews. It is organized into 4 focused views:

### 1. 📊 Model Audit & Trade-off
- **Live Membership Inference:** Run instant Black-Box Random Forest MIA or Gaussian LiRA attacks.
- **Risk Score Gauge:** Intuitive $0\text{--}100$ privacy leakage index categorized into risk bands.
- **Side-by-Side Pinning:** Pin any model (e.g. Overfit baseline) to compare directly against a defensive model (e.g. DP-SGD $\varepsilon=1$).
- **Privacy vs. Usefulness Curve:** Global interactive trade-off chart spanning all 11 model configurations.

### 2. 🔍 Patient Forensics & Exposure
- **Multi-Visit Leakage Analysis:** Direct comparison of attack susceptibility between single-admission patients and repeat-admission patients.
- **Most Exposed Canary Patients:** Profiles the top 5% most vulnerable patients in training data and highlights clinical risk factors (e.g., readmission status, length of stay).
- **Attribute Inference Audit:** Evaluates whether attacker can infer unrevealed demographic attributes (e.g., patient gender) from model confidence outputs.
- **Simple Attacks Matrix:** Baseline metric comparison (Loss, Confidence, Label-only attacks).

### 3. 🧪 DP & Calibration Ablations
- **LiRA vs. Chance Baseline (Null Check):** Empirical validation against a null distribution proving attack validity.
- **Probability Recalibration:** Displays raw vs. calibrated predictions, explaining how temperature and logistic calibration repair gradient-clipped probabilities.
- **Gradient Clipping Sweep:** Analysis of clipping norms $C \in [0.1, 10.0]$ under $\varepsilon = 10$.
- **Rényi DP Accounting:** Exact tracking of noise multiplier $\sigma$, sampling ratio, and privacy budget expenditure ($\delta = 10^{-5}$).

### 4. 🏥 Clinical Utility & Decision Thresholds
- **Operational Screening Triage:** Real-world metrics (Precision, Recall, Lift) when hospital staff screen the top 20% highest-risk patients.
- **Weight Decay vs. DP Comparison:** Side-by-side trade-off between empirical regularisation and mathematically provable DP.

---

## 🚀 Quickstart Guide

### 1. Prerequisites
- **Python 3.10+** or **Python 3.11** (recommended)
- Git

### 2. Installation
Clone the repository and set up a virtual environment:

```bash
# Clone the repository
git clone <repo-url>
cd privacy-audit

# Create and activate virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run Automated System Verification
Before starting the dashboard, verify that all models, data splits, and API endpoints are intact:

```bash
python verify_dashboard.py
```
*Expected Output:* `36 checks passed, 0 failed`.

### 4. Launch the Dashboard
Start the local Flask audit server:

```bash
python Dashboard/app.py
```
Open your browser and navigate to:
```text
http://127.0.0.1:5000
```

---

## 📊 Experimental Pipeline (Reproducing from Scratch)

If you wish to re-execute the experimental workflow, run the notebooks in sequence:

1. **`01_preprocessing_v2.ipynb`**: Cleans the Diabetes 130-US Hospitals dataset, isolates target vs. shadow splits by unique patient ID to prevent leakage across folds, and standardises continuous features.
2. **`02_train_v2.ipynb`**: Trains 40 core models across 5 random seeds (Overfit baseline, Early-stopped baseline, and DP-SGD $\varepsilon \in \{0.5, 1, 2, 5, 10, 100\}$ using Opacus).
3. **`03_metrics_thresholds_v2.ipynb`**: Computes discrimination metrics (ROC-AUC, PR-AUC), ECE calibration errors, and clinical decision screening metrics.
4. **`04_mia_and_extras_v2.ipynb`**: Fits black-box Random Forest MIA shadow models using Adversarial Robustness Toolbox (ART) and conducts attribute inference experiments.
5. **`05_lira_and_exposure_v2.ipynb` & `05b_lira_extend_v2.ipynb`**: Trains 32 shadow models per target architecture and computes Gaussian Likelihood Ratio Attack scores.
6. **`06_extra_analyses_v2.ipynb`**: Evaluates patient-level multi-visit leakage and performs gradient clipping norm sweeps.
7. **`07_lira_null_check_v2.ipynb`**: Audits out-of-world models to establish the empirical 0.50 AUC null baseline.

---

## 🛠️ Technology Stack

- **Machine Learning & DP:** PyTorch, Opacus (Rényi Differential Privacy), Scikit-Learn
- **Adversarial Auditing:** Adversarial Robustness Toolbox (ART), Custom NumPy Gaussian LiRA Engine
- **Data Engineering:** Pandas, NumPy
- **Dashboard Backend:** Flask, Python Threading
- **Dashboard Frontend:** Vanilla Modern JavaScript (ES6+), Semantic HTML5, CSS Variables Design System (Zero external CDN dependencies, self-hosted typography)

---

## 📄 License & Attribution

This project was developed as a Final Year Project (FYP) for the B.Sc. (Hons) in Artificial Intelligence.

- **Dataset:** Diabetes 130-US Hospitals Dataset (1999–2008), UCI Machine Learning Repository.
- **Author:** Zaahid Ahmad
- **Supervision:** Department of Computing / AI Research Project

For inquiries or academic citation details, please refer to [FinalReport.pdf](FinalReport.pdf).

