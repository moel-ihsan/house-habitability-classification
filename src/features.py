"""Ekstraksi fitur tekstur superpixel (Stage 1: 23 fitur) dan fitur image-level (Stage 2: 44 fitur).

Logika disalin identik dari 04b_svm_superpixel_training_nested_nonbalance.py,
06b_build_image_level_features_nested_nonbalance.py, dan 06c_build_image_level_features_full_image_nested.py.
"""

from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.config import FEATURE_PARAMS, GLCM_ANGLES


def quantize_gray(gray_u8: np.ndarray, levels: int) -> np.ndarray:
    q = np.floor(gray_u8.astype(np.float32) * (levels / 256.0)).astype(np.int32)
    return np.clip(q, 0, levels - 1).astype(np.uint8)


def glcm_entropy(glcm: np.ndarray) -> float:
    eps = 1e-12
    P = glcm.astype(np.float64)
    ent = -np.sum(P * np.log(P + eps), axis=(0, 1))
    return float(np.mean(ent))


def extract_superpixel_features(
    image_rgb: np.ndarray,
    segments: np.ndarray,
    sp_id: int,
    feat_params: Dict = None,
    gray_u8: np.ndarray = None,
) -> Tuple[np.ndarray, List[str]]:
    params = feat_params if feat_params is not None else FEATURE_PARAMS
    if gray_u8 is None:
        gray_u8 = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    sp_mask = (segments == int(sp_id)).astype(np.uint8)
    area = int(sp_mask.sum())
    ys, xs = np.where(sp_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(f"Superpixel {sp_id} kosong/tidak valid.")

    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()

    patch_masked = gray_u8[y1 : y2 + 1, x1 : x2 + 1].copy()
    patch_masked[sp_mask[y1 : y2 + 1, x1 : x2 + 1] == 0] = 0

    min_area = int(params.get("min_sp_area_for_glcm", 50))
    if area >= min_area:
        levels = int(params["glcm_levels"])
        patch_q = quantize_gray(patch_masked, levels=levels)
        glcm = graycomatrix(
            patch_q,
            distances=[int(params["glcm_distance"])],
            angles=GLCM_ANGLES,
            levels=levels,
            symmetric=True,
            normed=True,
        )
        glcm_feat = np.array(
            [
                float(np.mean(graycoprops(glcm, "contrast"))),
                float(np.mean(graycoprops(glcm, "homogeneity"))),
                float(np.mean(graycoprops(glcm, "energy"))),
                glcm_entropy(glcm),
            ],
            dtype=np.float32,
        )
    else:
        glcm_feat = np.zeros(4, dtype=np.float32)

    glcm_names = ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_entropy"]

    lbp_p = int(params["lbp_P"])
    lbp_r = float(params["lbp_R"])
    lbp_method = params["lbp_method"]
    lbp = local_binary_pattern(patch_masked, P=lbp_p, R=lbp_r, method=lbp_method)
    bins = lbp_p + 2 if lbp_method == "uniform" else int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins))
    hist = hist.astype(np.float32)
    s = hist.sum()
    if s > 0:
        hist /= s
    lbp_names = [f"lbp_bin_{i}" for i in range(len(hist))]

    extra_feat = np.array([area], dtype=np.float32)
    extra_names = ["sp_area"]

    feat_vector = np.concatenate([glcm_feat, hist, extra_feat]).astype(np.float32)
    return feat_vector, glcm_names + lbp_names + extra_names


def build_feature_matrix_for_segments(
    image_rgb: np.ndarray,
    segments: np.ndarray,
    feat_params: Dict = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    gray_u8 = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    sp_ids = np.unique(segments).astype(np.int32)
    X_list = []
    feat_names_final = None
    for sp_id in sp_ids:
        feat_vec, feat_names = extract_superpixel_features(
            image_rgb=image_rgb,
            segments=segments,
            sp_id=int(sp_id),
            feat_params=feat_params,
            gray_u8=gray_u8,
        )
        if feat_names_final is None:
            feat_names_final = feat_names
        X_list.append(feat_vec)

    X_sp = np.vstack(X_list).astype(np.float32)
    if np.isnan(X_sp).any() or np.isinf(X_sp).any():
        raise ValueError("Ekstraksi fitur superpixel menghasilkan NaN/Inf.")
    return sp_ids, X_sp, feat_names_final


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if len(x) == 0 or np.sum(w) == 0:
        return 0.0
    return float(np.sum(x * w) / np.sum(w))


def weighted_std(x: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if len(x) == 0 or np.sum(w) == 0:
        return 0.0
    mu = np.sum(x * w) / np.sum(w)
    var = np.sum(w * ((x - mu) ** 2)) / np.sum(w)
    return float(np.sqrt(var))


def extract_image_level_features(
    segments: np.ndarray,
    sp_ids: np.ndarray,
    y_pred_sp: np.ndarray,
    wall_mask_pred: np.ndarray,
    X_sp: np.ndarray,
    feature_names: List[str],
) -> Dict[str, float]:
    """Mengagregasi 23 fitur superpixel dalam ROI dinding menjadi 44 fitur image-level."""
    image_area = int(segments.size)
    sp_areas = np.array([(segments == int(sid)).sum() for sid in sp_ids], dtype=np.int32)
    y_pred_sp = np.asarray(y_pred_sp, dtype=np.int32)
    wall_flags = y_pred_sp == 1

    wall_sp_areas = sp_areas[wall_flags]
    X_wall = X_sp[wall_flags] if wall_flags.sum() > 0 else np.empty((0, X_sp.shape[1]))

    n_wall_components, _, stats, _ = cv2.connectedComponentsWithStats(
        wall_mask_pred.astype(np.uint8),
        connectivity=8,
    )
    largest_comp_area = (
        int(stats[1:, cv2.CC_STAT_AREA].max()) if n_wall_components > 1 else 0
    )

    out = {
        "image_area": image_area,
        "n_sp_total": int(len(sp_ids)),
        "n_sp_wall_pred": int(wall_flags.sum()),
        "n_sp_nonwall_pred": int((~wall_flags).sum()),
        "wall_sp_ratio": float(wall_flags.sum() / len(sp_ids)) if len(sp_ids) > 0 else 0.0,
        "wall_area_pred": int(wall_mask_pred.sum()),
        "wall_area_ratio_pred": float(wall_mask_pred.sum() / image_area),
        "mean_wall_sp_area": float(np.mean(wall_sp_areas)) if len(wall_sp_areas) > 0 else 0.0,
        "std_wall_sp_area": float(np.std(wall_sp_areas)) if len(wall_sp_areas) > 0 else 0.0,
        "min_wall_sp_area": float(np.min(wall_sp_areas)) if len(wall_sp_areas) > 0 else 0.0,
        "max_wall_sp_area": float(np.max(wall_sp_areas)) if len(wall_sp_areas) > 0 else 0.0,
        "median_wall_sp_area": float(np.median(wall_sp_areas)) if len(wall_sp_areas) > 0 else 0.0,
        "n_wall_components": int(max(0, n_wall_components - 1)),
        "largest_component_area": int(largest_comp_area),
        "largest_component_ratio": float(largest_comp_area / image_area),
        "no_wall_pred_flag": int(wall_flags.sum() == 0),
    }

    wstd_targets = {
        "glcm_contrast",
        "glcm_homogeneity",
        "glcm_energy",
        "glcm_entropy",
        "sp_area",
    }
    for j, name in enumerate(feature_names):
        out[f"{name}_wall_wmean"] = (
            weighted_mean(X_wall[:, j], wall_sp_areas) if len(wall_sp_areas) > 0 else 0.0
        )
        if name in wstd_targets:
            out[f"{name}_wall_wstd"] = (
                weighted_std(X_wall[:, j], wall_sp_areas) if len(wall_sp_areas) > 1 else 0.0
            )

    return out
