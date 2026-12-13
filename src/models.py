"""Utilitas model SVM, evaluasi klasifikasi, dan permutation feature importance.

Menggunakan cuML (GPU) jika tersedia seperti lingkungan Colab asli (Tabel 4.1),
dengan fallback otomatis ke scikit-learn SVC pada mesin CPU.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED

try:
    from cuml.svm import SVC as _SVC_IMPL
    SVM_BACKEND = "cuml"
except ImportError:
    from sklearn.svm import SVC as _SVC_IMPL
    SVM_BACKEND = "sklearn"


def make_svc(
    C: float,
    gamma: float | str,
    kernel: str = "rbf",
    probability: bool = False,
    random_state: int = RANDOM_SEED,
):
    """Membuat instance SVC dengan parameter terkunci sesuai SOT."""
    kwargs = {
        "C": float(C),
        "gamma": gamma if isinstance(gamma, str) else float(gamma),
        "kernel": kernel,
        "probability": probability,
        "random_state": random_state,
    }
    if SVM_BACKEND == "cuml":
        kwargs["output_type"] = "numpy"
    return _SVC_IMPL(**kwargs)


def make_stage2_pipeline(
    C: float = 10.0,
    gamma: float | str = 0.01,
    kernel: str = "rbf",
    probability: bool = True,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """Pipeline StandardScaler + SVM-Main sesuai 07b asli."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                make_svc(
                    C=C,
                    gamma=gamma,
                    kernel=kernel,
                    probability=probability,
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_stage2(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Menghitung seluruh metrik agregat dan per-kelas Stage 2 (tidak_layak=0, layak=1)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_tidak_layak": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_tidak_layak": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_tidak_layak": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_layak": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_layak": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_layak": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "cm_tn_tidak_layak": int(cm[0, 0]),
        "cm_fp_tidak_as_layak": int(cm[0, 1]),
        "cm_fn_layak_as_tidak": int(cm[1, 0]),
        "cm_tp_layak": int(cm[1, 1]),
    }


def evaluate_stage1(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Menghitung seluruh metrik agregat dan per-kelas Stage 1 (non-wall=0, wall=1)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    total = int(len(y_true))
    return {
        "total_superpixels": total,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_non_wall": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_wall": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_wall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_wall": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "ratio_sp_wall_gt": float((y_true == 1).sum() / total) if total > 0 else 0.0,
        "ratio_sp_wall_pred": float((y_pred == 1).sum() / total) if total > 0 else 0.0,
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def compute_permutation_importance(
    predict_fn,
    X: np.ndarray,
    y_true: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 10,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Permutation importance berbasis penurunan F1-Macro (Bab IV 4.8)."""
    X_arr = np.asarray(X, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=int)
    base_pred = np.asarray(predict_fn(X_arr), dtype=int)
    base_score = float(f1_score(y_true, base_pred, average="macro", zero_division=0))

    rng = np.random.default_rng(random_seed)
    rows = []
    for j, fname in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            X_perm = X_arr.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            perm_pred = np.asarray(predict_fn(X_perm), dtype=int)
            perm_score = float(f1_score(y_true, perm_pred, average="macro", zero_division=0))
            drops.append(base_score - perm_score)
        rows.append(
            {
                "feature": fname,
                "importance_mean": float(np.mean(drops)),
                "importance_std": float(np.std(drops, ddof=0)),
                "base_f1_macro": base_score,
            }
        )
    df = pd.DataFrame(rows).sort_values(
        ["importance_mean", "feature"], ascending=[False, True]
    ).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df
