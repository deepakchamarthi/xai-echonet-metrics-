# EchoNet-XAI: Quantitative Grad-CAM Metrics for Cardiac EF Models

This repository contains the core code and reference results for a quantitative Explainable AI (XAI – Explainable Artificial Intelligence) framework on the EchoNet-Dynamic echocardiography dataset. The goal is to move beyond purely visual Grad-CAM inspection and provide **four physiologically grounded metrics**:

- **LFOR** – Localized Fraction of Overlap along the myocardial ring  
- **ACS** – Area Coverage Score (cavity vs. ring emphasis)  
- **FW-IoU** – Frame-wise Intersection over Union  
- **BDI** – Blurred Difference Index (temporal robustness / stability)

All metrics operate on **per-frame Grad-CAM heatmaps** and **LV masks** from EchoNet-Dynamic, and are implemented in a simple NumPy-only style so they can be plugged into any cardiac video model.

---

## 1. Project overview

At a high level, this repository provides:

- A **preprocessing pipeline** to convert EchoNet-Dynamic `.avi` videos + expert tracings into fast `.npy` clips and masks.
- A **3D CNN baseline** (R(2+1)D-18) for **ejection fraction (EF) regression** on apical 4-chamber views.
- A **3D Grad-CAM implementation** for video models.
- **Robust metric implementations** for LFOR, ACS, FW-IoU, and BDI.
- A `results/` folder with **reference metrics, plots, and figures** used in the paper.

This repository is meant as a **reproducibility companion**: it exposes the exact metric definitions and processing steps, plus the summary outputs used in the manuscript.

> ⚠️ **No raw EchoNet-Dynamic data is included.**  
> You must register and download the dataset yourself from the official EchoNet-Dynamic site: see [Dataset](#3-dataset-echonet-dynamic) below.

---

## 2. Repository layout

After unzipping `src.zip` and `results.zip`, the repo is organized as:

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── data/
│   │   ├── preprocess_echonet.py   # CLI: raw EchoNet → clips/masks/meta.csv
│   │   └── echonet_npy.py          # Torch Dataset for preprocessed clips + masks
│   ├── metrics/
│   │   └── metrics.py              # LFOR, ACS, FW-IoU, BDI (NumPy implementations)
│   ├── models/
│   │   └── r2p1d.py                # R(2+1)D-18 EF regressor
│   ├── utils/
│   │   └── common.py               # Seed setting and small shared utilities
│   └── xai/
│       └── gradcam3d.py            # Grad-CAM for 3D CNNs (video models)
└── results/
    ├── echonet_xai_metrics.xlsx    # Summary metrics (by split / stratification)
    ├── metrics/                    # CSV logs and metric tables
    ├── plots/                      # Distribution plots / scatter plots / LaTeX tables
    ├── figures/                    # Example Grad-CAM + mask panels (paper-ready)
    ├── evidence/                   # Correlations, joined metrics, stratified stats
    ├── evidence_direct/            # Additional robustness / direct-heatmap analyses
    └── evidence_direct_test/       # Test-set variants of the above
