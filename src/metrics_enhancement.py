"""Metrik kualitas citra objektif (IE, SD, AG, PSNR, SSIM) dan skor fitness_balanced.

Logika disalin identik dari 01_enhancement_tuning_only_nested_revisi_split_cells_nonbalance.py.
"""

from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calc_entropy_gray(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-12)
    prob = prob[prob > 0]
    return float(-(prob * np.log2(prob)).sum())


def calc_std_gray(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray))


def calc_average_gradient(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.diff(gray, axis=1, append=gray[:, -1:])
    gy = np.diff(gray, axis=0, append=gray[-1:, :])
    return float(np.mean(np.sqrt((gx**2 + gy**2) / 2.0)))


def calc_fidelity_metrics(orig_bgr: np.ndarray, enh_bgr: np.ndarray) -> Dict[str, float]:
    g0 = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2GRAY)
    psnr = float(peak_signal_noise_ratio(g0, g1, data_range=255))
    ssim = float(structural_similarity(g0, g1, data_range=255))
    return {"PSNR": psnr, "SSIM": ssim}


def calc_all_image_quality_metrics(orig_bgr: np.ndarray, enh_bgr: np.ndarray) -> Dict[str, float]:
    out = {
        "IE": calc_entropy_gray(enh_bgr),
        "SD": calc_std_gray(enh_bgr),
        "AG": calc_average_gradient(enh_bgr),
    }
    out.update(calc_fidelity_metrics(orig_bgr, enh_bgr))
    return out


def add_minmax_fitness(
    df: pd.DataFrame,
    quality_cols: List[str],
    balanced_cols: List[str] | None = None,
    fitness_quality_col: str = "fitness_quality",
    fitness_balanced_col: str = "fitness_balanced",
) -> pd.DataFrame:
    df = df.copy()

    def minmax(series: pd.Series) -> pd.Series:
        vals = series.replace([np.inf, -np.inf], np.nan)
        lo, hi = vals.min(), vals.max()
        if pd.isna(lo) or pd.isna(hi):
            return pd.Series(0.0, index=df.index)
        if hi - lo < 1e-12:
            return pd.Series(1.0, index=df.index)
        return ((vals - lo) / (hi - lo)).fillna(0.0)

    for col in quality_cols:
        df[f"{col}_norm"] = minmax(df[col])
    df[fitness_quality_col] = df[[f"{col}_norm" for col in quality_cols]].mean(axis=1)

    if balanced_cols:
        for col in balanced_cols:
            df[f"{col}_norm"] = minmax(df[col])
        all_norm = [f"{col}_norm" for col in quality_cols + balanced_cols]
        df[fitness_balanced_col] = df[all_norm].mean(axis=1)

    return df
