# EchoNet fixed-predictor Grad-CAM analysis

For the current paper, use [`paper_reproduction/`](paper_reproduction/README.md), which contains the executed `q3q4_reconstruction_v1` analysis code, the archived configuration, dependencies and checkpoint verification instructions. The verified epoch-2 weights are at [`results/checkpoints/best.pt`](results/checkpoints/best.pt) and require **Git LFS**. Their SHA256 is `fe2d4cb465c39f4634b548d31b9f6af8da6e4ec2c47c75022fef69013b8c1771` (125,897,468 bytes). This replaces the incomplete checkpoint previously at that path.

The current code uses LV cavity attribution mass and standard IoU with a translated-mask control. Full execution requires authorised EchoNet data and external cohort ledgers; the archived configuration retains its original paths and hash guards. Checkpoint verification itself uses the CPU and does not require the dataset. No training recipe is asserted and no new experiment was run for this code/weights publication.

The older `src/` and result files remain historical material. Their metric definitions and measurements are not used as evidence for the current analysis. The following earlier README is retained for historical context only; its statements about the paper and reference results do not describe the current protocol. The [previous repository version](https://github.com/deepakchamarthi/xai-echonet-metrics-/tree/c836743cd496f4de202e5fdf5d6770c88c99e9c7) preserves the original contents.

---

## Historical README: EchoNet-XAI quantitative metrics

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
