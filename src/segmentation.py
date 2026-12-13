"""Fungsi segmentasi SLIC, majority voting, dan evaluasi ROI dinding.

Logika disalin identik dari 02_slic_and_majority_voting_nested_nonbalance.py
tanpa mengubah parameter maupun rumus perhitungan.
"""

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.segmentation import slic


def read_image_rgb(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Gagal membaca image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_mask_binary(path: str | Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Gagal membaca mask: {path}")
    return (mask > 0).astype(np.uint8)


def run_slic(
    image_rgb: np.ndarray,
    n_segments: int = 500,
    compactness: float = 20.0,
    sigma: float = 1.0,
    max_iter: int = 10,
) -> np.ndarray:
    img_lab = rgb2lab(image_rgb)
    return slic(
        img_lab,
        n_segments=int(n_segments),
        compactness=float(compactness),
        sigma=float(sigma),
        max_num_iter=int(max_iter),
        start_label=0,
        channel_axis=2,
    )


def assign_superpixel_labels(
    segments: np.ndarray,
    gt01: np.ndarray,
    threshold: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Majority voting: proporsi piksel dinding >= threshold -> label 1 (wall)."""
    if segments.shape != gt01.shape:
        raise ValueError(
            f"Shape segments dan gt01 tidak sama: segments={segments.shape}, gt01={gt01.shape}"
        )

    sp_ids = np.unique(segments).astype(np.int32)
    sp_labels = []
    frac_wall_per_sp = []

    for sp_id in sp_ids:
        sp_mask = segments == sp_id
        frac_wall = float(gt01[sp_mask].mean()) if sp_mask.sum() > 0 else 0.0
        sp_labels.append(1 if frac_wall >= threshold else 0)
        frac_wall_per_sp.append(frac_wall)

    return (
        sp_ids,
        np.array(sp_labels, dtype=np.int32),
        np.array(frac_wall_per_sp, dtype=np.float32),
    )


def build_roi_from_sp_labels(
    segments: np.ndarray,
    sp_ids: np.ndarray,
    sp_labels: np.ndarray,
) -> np.ndarray:
    roi01 = np.zeros_like(segments, dtype=np.uint8)
    for sp_id, lab in zip(sp_ids, sp_labels):
        if int(lab) == 1:
            roi01[segments == int(sp_id)] = 1
    return roi01


def calculate_undersegmentation_error(segments: np.ndarray, gt01: np.ndarray) -> float:
    gt_bool = gt01 > 0
    area_gt = int(gt_bool.sum())
    if area_gt == 0:
        return 0.0
    intersecting_ids = np.unique(segments[gt_bool])
    superpixel_mask = np.isin(segments, intersecting_ids)
    area_superpixels = int(superpixel_mask.sum())
    return float((area_superpixels - area_gt) / (area_gt + 1e-9))


def eval_roi_metrics(pred01: np.ndarray, gt01: np.ndarray) -> Dict[str, float]:
    pred = pred01.astype(bool)
    gt = gt01.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": float((tp + tn) / (tp + tn + fp + fn + eps)),
        "precision_wall": float(precision),
        "recall_wall": float(recall),
        "iou": float(tp / (tp + fp + fn + eps)),
        "dice": float((2 * tp) / (2 * tp + fp + fn + eps)),
        "f1_wall": float((2 * precision * recall) / (precision + recall + eps)),
    }


def boundary_band(mask01: np.ndarray, band: int = 3) -> np.ndarray:
    m = mask01.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    dil = cv2.dilate(m, k, iterations=1)
    ero = cv2.erode(m, k, iterations=1)
    return (dil > 0) & (ero == 0)


def eval_boundary_iou(pred01: np.ndarray, gt01: np.ndarray, band: int = 3) -> float:
    pred = pred01.astype(bool)
    gt = gt01.astype(bool)
    b_region = boundary_band(gt01, band=band)
    if b_region.sum() == 0:
        return 0.0
    pred_b = pred[b_region]
    gt_b = gt[b_region]
    tp = int(np.logical_and(pred_b, gt_b).sum())
    fp = int(np.logical_and(pred_b, ~gt_b).sum())
    fn = int(np.logical_and(~pred_b, gt_b).sum())
    return float(tp / (tp + fp + fn + 1e-9))
