"""Modul inferensi end-to-end untuk demo klasifikasi kelayakan hunian.

Menjalankan bobot eksak model SVM RBF hasil pelatihan eksperimen tesis (cuML -> .npz)
tanpa pelatihan ulang dan tanpa ketergantungan GPU/cuML:
1. Resize citra ke 250x250 (sesuai resolusi pelatihan 62.500 piksel).
2. Enhancement on-the-fly (src/enhancement_on_the_fly_utils.py).
3. Segmentasi SLIC 500 superpixel (src/segmentation.py).
4. Ekstraksi 23 fitur superpixel GLCM + LBP + area (src/features.py).
5. Stage 1 SVM (deteksi ROI dinding) untuk mode Two-Stage ROI, atau seluruh superpixel
   untuk mode Full-Image Ablation.
6. Agregasi 44 fitur image-level (src/features.py).
7. Stage 2 SVM + kalibrasi probabilitas Platt (Layak Huni vs Tidak Layak Huni).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, Mapping

import cv2
import numpy as np
from skimage.segmentation import mark_boundaries

from src.config import (
    FEATURE_PARAMS,
    MODELS_DIR,
    SLIC_PARAMS,
    load_enhancement_config,
)
from src.enhancement_on_the_fly_utils import apply_enhancement_by_scenario
from src.features import build_feature_matrix_for_segments, extract_image_level_features
from src.metrics_enhancement import calc_all_image_quality_metrics
from src.segmentation import build_roi_from_sp_labels, run_slic

TARGET_IMAGE_SIZE = (250, 250)
# Batas tertile L* CIELAB dari 214 citra uji (Gelap <= 48.446, Normal <= 53.629, Terang > 53.629)
L_STAR_T1 = 48.446
L_STAR_T2 = 53.629


def load_npz_model(kind: str, scenario_key: str) -> Dict[str, Any]:
    """Memuat artefak bobot SVM RBF eksak (.npz) secara relatif terhadap root repo."""
    path: Path = MODELS_DIR / kind / f"{scenario_key}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Artefak model tidak ditemukan: {path}")
    raw = np.load(path, allow_pickle=True)
    sv = raw["support_vectors"].astype(np.float32)
    return {
        "kind": kind,
        "scenario_key": scenario_key,
        "support_vectors": sv,
        "sv_sq": np.sum(sv * sv, axis=1).astype(np.float32),
        "dual_coef": raw["dual_coef"].astype(np.float32).reshape(-1),
        "intercept": float(raw["intercept"]),
        "gamma": float(raw["gamma"]),
        "has_platt": bool(raw["has_platt"]),
        "probA": float(raw["probA"]) if bool(raw["has_platt"]) else None,
        "probB": float(raw["probB"]) if bool(raw["has_platt"]) else None,
        "scaler_mean": raw["scaler_mean"].astype(np.float64),
        "scaler_scale": raw["scaler_scale"].astype(np.float64),
        "feature_names": [str(x) for x in raw["feature_names"].tolist()],
        "C": float(raw["C"]),
        "random_seed": int(raw["random_seed"]),
        "n_support": int(sv.shape[0]),
    }


def predict_rbf_svm(
    model: Dict[str, Any],
    X: np.ndarray,
    batch_size: int = 64,
) -> Dict[str, np.ndarray]:
    """Inferensi SVM kernel RBF eksak (identik dengan cuML float32 + Platt scaling)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    Xs = ((X_arr - model["scaler_mean"]) / model["scaler_scale"]).astype(np.float32)
    sv = model["support_vectors"]
    sv_sq = model["sv_sq"]
    dc = model["dual_coef"]
    gamma = model["gamma"]
    intercept = model["intercept"]

    n = len(Xs)
    scores = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        xb = Xs[start : start + batch_size]
        xb_sq = np.sum(xb * xb, axis=1, keepdims=True)
        dist2 = np.maximum(xb_sq + sv_sq[None, :] - 2.0 * (xb @ sv.T), 0.0)
        K = np.exp(-gamma * dist2)
        scores[start : start + batch_size] = K @ dc + intercept

    if model["has_platt"]:
        z = np.clip(model["probA"] * scores + model["probB"], -500.0, 500.0)
        prob_pos = 1.0 / (1.0 + np.exp(z))
        preds = (prob_pos >= 0.5).astype(np.int32)
    else:
        prob_pos = None
        preds = (scores >= 0.0).astype(np.int32)

    return {
        "preds": preds,
        "prob_pos": prob_pos,
        "scores": scores,
    }


def _shannon_entropy(p1: float) -> float:
    p1 = min(max(float(p1), 1e-12), 1.0 - 1e-12)
    p0 = 1.0 - p1
    return float(-(p0 * math.log(p0) + p1 * math.log(p1)))


def classify_feature_vector(
    features: Mapping[str, float],
    stage2_model: Dict[str, Any],
) -> Dict[str, Any]:
    """Menjalankan prediksi Stage 2 dari dictionary 44 fitur image-level."""
    fnames = stage2_model["feature_names"]
    vec = np.array([float(features[name]) for name in fnames], dtype=np.float64)
    res = predict_rbf_svm(stage2_model, vec)
    pred_int = int(res["preds"][0])
    prob_layak = float(res["prob_pos"][0])
    prob_tidak_layak = float(1.0 - prob_layak)
    confidence = max(prob_layak, prob_tidak_layak)
    margin = abs(prob_layak - prob_tidak_layak)
    entropy = _shannon_entropy(prob_layak)

    return {
        "pred_int": pred_int,
        "pred_label": "Habitable" if pred_int == 1 else "Non-Habitable",
        "pred_code": "layak" if pred_int == 1 else "tidak_layak",
        "prob_layak": prob_layak,
        "prob_tidak_layak": prob_tidak_layak,
        "confidence": confidence,
        "margin": margin,
        "entropy": entropy,
        "decision_score": float(res["scores"][0]),
    }


def compute_mean_l_star(image_rgb: np.ndarray) -> float:
    """Menghitung rata-rata kanal kecerahan L* (skala 0-100 CIELAB) seperti di tesis."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    return float(lab[:, :, 0].mean() * (100.0 / 255.0))


def classify_lighting_group(mean_l_star: float) -> str:
    if mean_l_star <= L_STAR_T1:
        return "Dark"
    if mean_l_star <= L_STAR_T2:
        return "Normal"
    return "Bright"


def render_slic_and_roi_overlay(
    image_rgb: np.ndarray,
    segments: np.ndarray,
    wall_mask_pred: np.ndarray,
    is_full_image: bool = False,
) -> np.ndarray:
    """Membuat visualisasi batas SLIC + sorotan ROI dinding prediksi Stage 1."""
    base = image_rgb.astype(np.float32) / 255.0
    if is_full_image:
        vis = mark_boundaries(base, segments, color=(0.08, 0.72, 0.65), mode="thin")
        return np.clip(vis * 255.0, 0, 255).astype(np.uint8)

    mask_bool = wall_mask_pred.astype(bool)
    tinted = base.copy()
    # Redupkan area non-dinding dan beri aksen teal/hijau lembut pada area dinding ROI
    tinted[~mask_bool] = tinted[~mask_bool] * 0.38
    tint_color = np.array([0.08, 0.78, 0.65], dtype=np.float32)
    tinted[mask_bool] = 0.68 * tinted[mask_bool] + 0.32 * tint_color

    vis = mark_boundaries(tinted, segments, color=(0.85, 0.92, 0.95), mode="thin")
    # Garis kontur tegas di batas ROI dinding
    contours, _ = cv2.findContours(
        wall_mask_pred.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    vis_u8 = np.clip(vis * 255.0, 0, 255).astype(np.uint8)
    cv2.drawContours(vis_u8, contours, -1, (20, 224, 185), thickness=2)
    return vis_u8


def classify_uploaded_image(
    image_rgb: np.ndarray,
    scenario_key: str = "clahe_nested",
    pipeline_mode: str = "roi",
    stage1_model: Dict[str, Any] | None = None,
    stage2_model: Dict[str, Any] | None = None,
    meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Menjalankan pipeline lengkap dari citra RGB unggahan hingga prediksi Stage 2."""
    t_total_0 = time.perf_counter()
    if meta is None:
        meta = load_enhancement_config()

    # 1. Resize ke 250x250 (sesuai resolusi pelatihan)
    h, w = image_rgb.shape[:2]
    interp = cv2.INTER_AREA if (h > 250 or w > 250) else cv2.INTER_LINEAR
    orig_250_rgb = cv2.resize(image_rgb, TARGET_IMAGE_SIZE, interpolation=interp)
    orig_250_bgr = cv2.cvtColor(orig_250_rgb, cv2.COLOR_RGB2BGR)

    mean_l_orig = compute_mean_l_star(orig_250_rgb)
    lighting_group = classify_lighting_group(mean_l_orig)

    # 2. Enhancement on-the-fly
    t0 = time.perf_counter()
    enh_250_bgr = apply_enhancement_by_scenario(orig_250_bgr, scenario_key, meta)
    enh_250_rgb = cv2.cvtColor(enh_250_bgr, cv2.COLOR_BGR2RGB)
    t_enh = time.perf_counter() - t0

    mean_l_enh = compute_mean_l_star(enh_250_rgb)
    quality_metrics = calc_all_image_quality_metrics(orig_250_bgr, enh_250_bgr)
    quality_metrics["mean_L_orig"] = mean_l_orig
    quality_metrics["mean_L_enh"] = mean_l_enh
    quality_metrics["lighting_group"] = lighting_group

    # 3. Segmentasi SLIC + Ekstraksi 23 fitur superpixel
    t0 = time.perf_counter()
    segments = run_slic(
        enh_250_rgb,
        n_segments=SLIC_PARAMS["n_segments"],
        compactness=SLIC_PARAMS["compactness"],
        sigma=SLIC_PARAMS["sigma"],
        max_iter=SLIC_PARAMS["max_iter"],
    )
    sp_ids, X_sp, sp_feat_names = build_feature_matrix_for_segments(
        enh_250_rgb,
        segments,
        feat_params=FEATURE_PARAMS,
    )
    t_slic_feat = time.perf_counter() - t0

    # 4. Stage 1 ROI (Two-Stage) vs Full-Image Ablation
    t0 = time.perf_counter()
    is_full = pipeline_mode == "full_image"
    if is_full:
        y_pred_sp = np.ones(len(sp_ids), dtype=np.int32)
        wall_mask_pred = np.ones(segments.shape, dtype=np.uint8)
        s1_model_used = None
    else:
        s1_model_used = (
            stage1_model if stage1_model is not None else load_npz_model("stage1", scenario_key)
        )
        s1_out = predict_rbf_svm(s1_model_used, X_sp, batch_size=64)
        y_pred_sp = s1_out["preds"]
        wall_mask_pred = build_roi_from_sp_labels(segments, sp_ids, y_pred_sp)
    t_stage1 = time.perf_counter() - t0

    # 5. Agregasi 44 fitur image-level + Stage 2 SVM
    t0 = time.perf_counter()
    img_features = extract_image_level_features(
        segments=segments,
        sp_ids=sp_ids,
        y_pred_sp=y_pred_sp,
        wall_mask_pred=wall_mask_pred,
        X_sp=X_sp,
        feature_names=sp_feat_names,
    )
    s2_kind = "stage2_full" if is_full else "stage2_roi"
    s2_model_used = (
        stage2_model if stage2_model is not None else load_npz_model(s2_kind, scenario_key)
    )
    prediction = classify_feature_vector(img_features, s2_model_used)
    t_stage2 = time.perf_counter() - t0

    overlay_rgb = render_slic_and_roi_overlay(
        enh_250_rgb, segments, wall_mask_pred, is_full_image=is_full
    )

    return {
        "prediction": prediction,
        "orig_rgb": orig_250_rgb,
        "enh_rgb": enh_250_rgb,
        "overlay_rgb": overlay_rgb,
        "quality_metrics": quality_metrics,
        "features": img_features,
        "stage1_summary": {
            "n_sp_total": int(len(sp_ids)),
            "n_sp_wall": int((y_pred_sp == 1).sum()),
            "wall_sp_ratio": float(img_features["wall_sp_ratio"]),
            "wall_area_ratio": float(img_features["wall_area_ratio_pred"]),
            "n_wall_components": int(img_features["n_wall_components"]),
            "no_wall_detected": bool(img_features["no_wall_pred_flag"] == 1),
        },
        "timings": {
            "enhancement_s": t_enh,
            "slic_and_features_s": t_slic_feat,
            "stage1_s": t_stage1,
            "stage2_s": t_stage2,
            "total_s": time.perf_counter() - t_total_0,
        },
        "pipeline_mode": pipeline_mode,
        "scenario_key": scenario_key,
    }
