"""Konfigurasi terpusat dan path relatif untuk seluruh pipeline penelitian."""

from pathlib import Path
import json
import numpy as np

# Root repositori ditentukan relatif terhadap file ini (src/config.py -> repo root)
REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_IMAGES_DIR = RAW_DATA_DIR / "images"
RAW_MASKS_DIR = RAW_DATA_DIR / "masks"

PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = PROCESSED_DIR / "metadata"
CONFIG_DIR = PROCESSED_DIR / "config"
FEATURES_ROI_DIR = PROCESSED_DIR / "features_roi"
FEATURES_FULL_IMAGE_DIR = PROCESSED_DIR / "features_full_image"

OUTPUTS_DIR = REPO_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
DOCS_DIR = REPO_ROOT / "docs"
MODELS_DIR = REPO_ROOT / "models"

# Seed acak terkunci sesuai kode asli (Bab IV)
RANDOM_SEED = 42

# Daftar 8 skenario eksperimen sesuai urutan SOT
SCENARIOS = [
    "baseline_nested",
    "wb_nested",
    "clahe_nested",
    "retinex_nested",
    "wb_clahe_nested",
    "wb_retinex_nested",
    "clahe_retinex_nested",
    "wb_clahe_retinex_nested",
]

SCENARIO_DISPLAY_NAMES = {
    "baseline_nested": "Baseline",
    "wb_nested": "WB",
    "clahe_nested": "CLAHE",
    "retinex_nested": "Retinex",
    "wb_clahe_nested": "WB+CLAHE",
    "wb_retinex_nested": "WB+Retinex",
    "clahe_retinex_nested": "CLAHE+Retinex",
    "wb_clahe_retinex_nested": "WB+CLAHE+Retinex",
}

# Mapping label Stage 2 (identik dengan 07b & 08b asli)
LABEL_TO_INT = {"tidak_layak": 0, "layak": 1}
INT_TO_LABEL = {0: "tidak_layak", 1: "layak"}

# Parameter SLIC & Majority Voting terkunci (Tabel 3.4, 5.4, 5.10)
SLIC_PARAMS = {
    "n_segments": 500,
    "compactness": 20.0,
    "sigma": 1.0,
    "max_iter": 10,
    "voting_thr": 0.45,
}

# Parameter Ekstraksi Fitur terkunci (Tabel 3.5, 5.4, 5.10)
FEATURE_PARAMS = {
    "glcm_distance": 3,
    "glcm_levels": 8,
    "lbp_P": 16,
    "lbp_R": 1.0,
    "lbp_method": "uniform",
    "min_sp_area_for_glcm": 50,
}

GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

# Parameter SVM terkunci (Tabel 3.7, 5.6, 5.8, 5.10)
STAGE1_SVM_PARAMS = {"C": 20.0, "gamma": 0.1, "kernel": "rbf"}
STAGE2_SVM_PARAMS = {"C": 10.0, "gamma": 0.01, "kernel": "rbf"}

# Grid tuning baseline asli
STAGE2_PARAM_GRID = {
    "svm__C": [0.1, 1, 10, 100],
    "svm__gamma": ["scale", 0.01, 0.9, 1],
}


def load_enhancement_config() -> dict:
    """Memuat konfigurasi enhancement on-the-fly yang telah dikunci."""
    meta_path = CONFIG_DIR / "enhancement_config_meta_on_the_fly.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_feature_schema() -> dict:
    """Memuat skema 23 fitur Stage 1 dan 44 fitur Stage 2."""
    schema_path = CONFIG_DIR / "image_level_feature_schema.json"
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_local_image_path(image_id: str, split: str) -> Path:
    """Menyelesaikan path citra lokal secara relatif berdasarkan image_id dan split ('train'/'test')."""
    return RAW_IMAGES_DIR / split / f"{str(image_id).strip()}.jpg"


def resolve_local_mask_path(image_id: str, split: str) -> Path:
    """Menyelesaikan path mask dinding lokal secara relatif berdasarkan image_id dan split ('train'/'test')."""
    return RAW_MASKS_DIR / split / f"{str(image_id).strip()}_mask.png"
