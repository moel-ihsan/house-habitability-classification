<picture>
  <source media="(prefers-color-scheme: dark)" srcset="app/assets/brand/svg/07-lockup-mark-for-dark-bg.svg">
  <img alt="HabitaWall — Illumination-Aware House Habitability Classification" src="app/assets/brand/svg/06-lockup-mark-for-light-bg.svg" width="230">
</picture>

# Illumination-Aware Wall ROI-Based House Habitability Classification

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-C85518?logo=streamlit)](https://habitawall.streamlit.app/)
[![Journal Article](https://img.shields.io/badge/Journal%20Article-In%20Preparation-4A6FA5)](#)
[![UGM Thesis](https://img.shields.io/badge/UGM%20ETD-M.Cs.%20Thesis%202026-18204B)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-157A6E.svg)](LICENSE)

Official research codebase, experimental notebooks, exported model weights, and interactive Streamlit application for the **Universitas Gadjah Mada M.Cs. Thesis (2026)** (*A Classification Model for Assessing House Habitability Based on Wall Conditions Using Texture Analysis Under Varying Lighting Conditions*) and the accompanying **journal manuscript** (*Illumination-Aware Wall ROI-Based Texture Classification for Image-Based House Habitability Assessment*).

This study evaluates an **illumination-aware two-stage classification pipeline** on **1,069 front-view residential house images** (`250x250` px; `550` Non-Habitable, `519` Habitable) under uncontrolled outdoor lighting. Using a leakage-free nested split (`Subset A = 641`, `Subset B = 214`, `Independent Test = 214`), Stage 1 segments SLIC superpixels (`n_segments=500`, `compactness=20`) and classifies wall vs. non-wall regions with an RBF SVM (`23` features), while Stage 2 aggregates the predicted wall ROI into `44` texture and geometry features (GLCM, uniform LBP, ROI geometry) for final house-level habitability classification.

---

## Links & Interactive Demo

- **Live Streamlit Application**: https://habitawall.streamlit.app/
- **GitHub Repository**: https://github.com/yullasepratiwi/house-habitability-classification
- **Journal Article**: *(forthcoming)*
- **UGM M.Cs. Thesis (ETD Repository)**: *(forthcoming)*

> **Note on Raw Field Images & Pretrained Checkpoints**: The 1,069 raw residential photos from Pekanbaru, Indonesia are excluded from this public repository via `.gitignore` (`data/raw/`) to protect resident privacy. All aggregated 44-dimensional feature tables (`data/processed/`), verified evaluation outputs (`outputs/`), 6 representative test samples (`app/assets/samples/`), and all **24 exact trained models** (`models/stage1/`, `models/stage2_roi/`, `models/stage2_full/`) are included in portable CPU `.npz` format with **214/214 (100%)** prediction agreement against the original GPU (`cuML`) runs.

---

## Evaluated Illumination Enhancement Scenarios (8 Setups)

All eight scenarios are applied identically on the fly across training and testing with locked hyperparameters (`RANDOM_SEED = 42`):

| Scenario | Scenario Key | Core Transformation | Locked Parameters |
| :--- | :--- | :--- | :--- |
| **Baseline** | `baseline_nested` | Original RGB | No illumination preprocessing |
| **WB** | `wb_nested` | Gray-World White Balance | Channel mean equalization |
| **CLAHE** | `clahe_nested` | CIELAB L* CLAHE + Bilateral Filter | `clip_limit=3.0`, `tile=(4,4)`, `sigma_s=30`, `sigma_r=30`, `r=1` |
| **Retinex** | `retinex_nested` | Multi-Scale Retinex (MSRCR) | `sigma=(20,100,300)`, `clip=(5,95)`, `G=192`, `b=-30`, `alpha=125`, `beta=46` |
| **WB+CLAHE** | `wb_clahe_nested` | Sequential WB -> CLAHE | Locked WB followed by CLAHE |
| **WB+Retinex** | `wb_retinex_nested` | Sequential WB -> Retinex | Locked WB followed by MSRCR |
| **CLAHE+Retinex** | `clahe_retinex_nested` | Sequential CLAHE -> Retinex | Locked CLAHE followed by MSRCR |
| **WB+CLAHE+Retinex** | `wb_clahe_retinex_nested` | Full 3-Step Chain | Locked WB -> CLAHE -> MSRCR |

---

## Key Held-Out Test Results (`N = 214`)

| Scenario | Stage 1 F1 | Stage 2 CV F1 | Stage 2 ROI F1 | Accuracy | Correct (/214) | Full-Image Ablation F1 | Delta vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLAHE** | 0.5347 | 0.8504 | **0.8271** | **82.71%** | **177** | **0.8318** | **+0.0841 (+11.32%)** |
| CLAHE+Retinex | 0.5483 | 0.8549 | 0.8130 | 81.31% | 174 | 0.8084 | +0.0700 (+9.43%) |
| WB+CLAHE+Retinex | **0.5497** | **0.8731** | 0.8083 | 80.84% | 173 | 0.8131 | +0.0653 (+8.79%) |
| WB+CLAHE | 0.5331 | 0.8363 | 0.7990 | 79.91% | 171 | 0.8131 | +0.0560 (+7.54%) |
| WB | 0.4900 | 0.7369 | 0.7556 | 75.70% | 162 | 0.8083 | +0.0127 (+1.70%) |
| WB+Retinex | 0.5084 | 0.7546 | 0.7519 | 75.23% | 161 | 0.7897 | +0.0089 (+1.20%) |
| Baseline | 0.4930 | 0.7751 | 0.7430 | 74.30% | 159 | 0.8178 | 0.0000 (0.00%) |
| Retinex | 0.5101 | 0.7930 | 0.7288 | 72.90% | 156 | 0.7617 | -0.0142 (-1.91%) |

### Highlights
- **CLAHE Leads Stage 2 Habitability Classification**: Standalone **CLAHE** achieves peak Stage 2 ROI performance (`0.8271` F1-Macro, `82.71%` accuracy, `177/214` correct) with a small generalization gap (`+0.0233`), whereas standalone **Retinex** drops below Baseline (`0.7288`).
- **Strongest Gains on Dark and Normal Images**: Across CIELAB $L^*$ tertile subgroups, CLAHE improves **Dark** images (`n = 72`, $L^*$: 34.63 to 48.44) from `0.6857` to **`0.8268`** (`+0.1411`) and **Normal** images (`n = 70`, $L^*$: 48.46 to 53.56) from `0.7141` to **`0.8426`** (`+0.1285`), yielding `+18` net corrected predictions (`34` fixed vs. `16` regressed).
- **Stage 1 vs. Stage 2 Feature Shift**: Permutation importance reveals that **GLCM** dominates Stage 1 wall detection (mean `0.0086` vs. LBP `0.0014`), whereas **LBP** dominates Stage 2 house-level classification (mean `0.0100` vs. GLCM `0.0052`, occupying `55/80` Top-10 slots and ranking `#1` in all 8 scenarios).
- **Full-Image Ablation**: Removing Stage 1 wall masking yields higher test F1-Macro in `7/8` scenarios (peaking at `0.8318` under CLAHE), showing that non-wall context cues also carry predictive signal alongside isolated wall texture.

---

## Repository Structure & Execution Order

### 1. Core Python Modules (`src/`) & Exported Models (`models/`)
- `src/config.py`: centralized relative paths, locked hyperparameters (`SLIC`, `GLCM`, `LBP`, `SVM`), and `RANDOM_SEED = 42`
- `src/enhancement_on_the_fly_utils.py`: Gray-World WB, CLAHE + Bilateral Filter, and MSRCR Retinex implementations
- `src/segmentation.py`: SLIC superpixel generation, majority voting, and ROI overlap metrics
- `src/features.py`: 23-feature superpixel extraction (Stage 1) and 44-feature image-level aggregation (Stage 2)
- `src/metrics_enhancement.py`: objective quality metrics (`IE`, `SD`, `AG`, `PSNR`, `SSIM`, `fitness_balanced`)
- `src/models.py`: RBF SVM training (`cuML` GPU with `scikit-learn` CPU fallback) and permutation importance
- `src/inference.py`: end-to-end live inference pipeline (`Resize 250x250 -> Enhancement -> SLIC -> Stage 1 SVM -> 44 Features -> Stage 2 SVM`)
- `src/reproduce_stage2.py`: fast reproduction script for Stage 2 ROI and Full-Image Ablation across all 8 scenarios
- `models/{stage1,stage2_roi,stage2_full}/`: 24 exact `.npz` model checkpoints (8 scenarios x 3 models)

### 2. Experimental Notebooks (`notebooks/`, ordered `01_` to `23_`)
- **Split, SLIC & Enhancement Tuning**: `01_nested_split.ipynb` through `04_enhancement_tuning_on_the_fly.ipynb`
- **Baseline & Enhancement Stage 1 / Stage 2 Training**: `05_baseline_slic_and_voting.ipynb` through `16_summary_all_scenarios.ipynb`
- **Ablation, Lighting Subgroups & Permutation Importance**: `17_full_image_features_baseline.ipynb` through `23_feature_importance_visuals.ipynb`

### 3. Verified Outputs, Data & Interactive Application
- `data/processed/`: locked configs, nested split metadata, and 44-feature CSVs for all 8 ROI and Full-Image setups
- `outputs/tables/` & `outputs/figures/`: 15 verified evaluation tables and 7 publication figures
- `app/Beranda.py` & `app/utils.py`: single-page 4-tab Streamlit dashboard (Live Demo, Benchmarks & Evaluation, Methodology & Features, Research & Citation)
- `app/assets/brand/`: palette-adapted HabitaWall SVG logo set (`svg/`) and 64x64 browser favicon (`png/favicon-64.png`)
- `tests/test_app_numbers.py`: automated verification suite checking exact model fidelity, SOT metrics, and Streamlit rendering

---

## Environment Setup & Reproduction

Prerequisite: **Python 3.12**

```bash
git clone https://github.com/yullasepratiwi/house-habitability-classification.git
cd house-habitability-classification

python3.12 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Run the Interactive Streamlit Application
```bash
streamlit run app/Beranda.py
```

### Reproduce Stage 2 & Full-Image Ablation Results
```bash
python src/reproduce_stage2.py
```

### Run Automated Verification Tests
```bash
pytest -v tests/test_app_numbers.py
```

> **Reproducing Full Stage 1 Runs from Raw Images**: Place the local 250x250 house images and binary wall masks under `data/raw/images/{train,test}/` and `data/raw/masks/{train,test}/`, then execute `notebooks/01_nested_split.ipynb` through `notebooks/23_feature_importance_visuals.ipynb`. Original Stage 1 training (`331,922` superpixels) was conducted on Google Colaboratory (NVIDIA Tesla T4, CUDA 13.0, `cuML` `SVC`).

---

## Citation

```bibtex
@mastersthesis{pratiwi2026model,
  title  = {A Classification Model for Assessing House Habitability Based on Wall Conditions Using Texture Analysis Under Varying Lighting Conditions},
  author = {Pratiwi, Yullase},
  school = {Department of Computer Science and Electronics, Universitas Gadjah Mada},
  year   = {2026},
  url    = {#}
}

@article{pratiwi2026illumination,
  title   = {Illumination-Aware Wall ROI-Based Texture Classification for Image-Based House Habitability Assessment},
  author  = {Pratiwi, Yullase and Wahyono and Jo, Kang Hyun},
  journal = {Manuscript in Preparation},
  year    = {2026},
  url     = {#}
}
```

---

## Authors & Affiliation

- **Yullase Pratiwi** — Lead Researcher & M.Cs. Candidate, Department of Computer Science and Electronics, Universitas Gadjah Mada
- **Wahyono, Ph.D.** — Thesis Supervisor & Corresponding Author, Department of Computer Science and Electronics, Universitas Gadjah Mada
- **Kang Hyun Jo** — Journal Co-Author, Department of Electrical Engineering, University of Ulsan, Republic of Korea

## License

Source code in this repository is released under the **MIT License** — see [LICENSE](LICENSE).
