"""Skrip reproduksi Stage 2 (SVM-Main ROI Dinding & Ablasi Citra Penuh) dari fitur teragregasi.

Dapat dijalankan langsung di mesin bersih tanpa mengunduh foto mentah Pemkot Pekanbaru:
    python src/reproduce_stage2.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    FEATURES_FULL_IMAGE_DIR,
    FEATURES_ROI_DIR,
    LABEL_TO_INT,
    METADATA_DIR,
    RANDOM_SEED,
    SCENARIO_DISPLAY_NAMES,
    SCENARIOS,
    STAGE2_SVM_PARAMS,
    TABLES_DIR,
    load_feature_schema,
)
from src.models import SVM_BACKEND, evaluate_stage2, make_stage2_pipeline


def _load_y(df: pd.DataFrame, id_to_label: dict[str, str]) -> np.ndarray:
    for col in ("label", "true_label"):
        if col in df.columns:
            return df[col].astype(str).str.strip().str.lower().map(LABEL_TO_INT).values
    return df["image_id"].astype(str).str.strip().map(id_to_label).map(LABEL_TO_INT).values


def main() -> None:
    feat_cols = load_feature_schema()["feature_cols"]
    df_test_meta = pd.read_csv(METADATA_DIR / "data_test_baseline_nested.csv")
    id_to_label = dict(
        zip(
            df_test_meta["image_id"].astype(str).str.strip(),
            df_test_meta["label"].astype(str).str.strip().str.lower(),
        )
    )
    df_sot = pd.read_csv(TABLES_DIR / "07_stage2_test_results.csv").set_index("skenario")

    print(f"=== Reproduksi Stage 2 (Backend: {SVM_BACKEND}, C={STAGE2_SVM_PARAMS['C']}, gamma={STAGE2_SVM_PARAMS['gamma']}, seed={RANDOM_SEED}) ===")
    print(f"{'Skenario':18s} | {'CV F1':>7s} | {'Test F1 (Run)':>13s} | {'SOT (cuML)':>10s} | {'Delta':>7s}")
    print("-" * 68)
    for sc in SCENARIOS:
        df_tr = pd.read_csv(FEATURES_ROI_DIR / f"train_image_features_{sc}.csv")
        df_te = pd.read_csv(FEATURES_ROI_DIR / f"test_image_level_features_{sc}.csv")
        df_tr["image_id"] = df_tr["image_id"].astype(str).str.strip()
        df_tr = df_tr.sort_values("image_id").reset_index(drop=True)

        X_tr = df_tr[feat_cols].values.astype(np.float32)
        y_tr = _load_y(df_tr, id_to_label)
        X_te = df_te[feat_cols].values.astype(np.float32)
        y_te = _load_y(df_te, id_to_label)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        cv_scores = []
        for tr_i, va_i in cv.split(X_tr, y_tr):
            pipe = make_stage2_pipeline(
                C=STAGE2_SVM_PARAMS["C"],
                gamma=STAGE2_SVM_PARAMS["gamma"],
                kernel=STAGE2_SVM_PARAMS["kernel"],
                probability=True,
                random_state=RANDOM_SEED,
            )
            pipe.fit(X_tr[tr_i], y_tr[tr_i])
            pred_va = np.argmax(pipe.predict_proba(X_tr[va_i]), axis=1)
            cv_scores.append(evaluate_stage2(y_tr[va_i], pred_va)["f1_macro"])

        pipe = make_stage2_pipeline(
            C=STAGE2_SVM_PARAMS["C"],
            gamma=STAGE2_SVM_PARAMS["gamma"],
            kernel=STAGE2_SVM_PARAMS["kernel"],
            probability=True,
            random_state=RANDOM_SEED,
        )
        pipe.fit(X_tr, y_tr)
        pred_te = np.argmax(pipe.predict_proba(X_te), axis=1)
        m = evaluate_stage2(y_te, pred_te)
        lbl = SCENARIO_DISPLAY_NAMES[sc]
        sot_val = float(df_sot.loc[lbl, "f1_macro"])
        print(f"{lbl:18s} | {np.mean(cv_scores):7.4f} | {m['f1_macro']:13.4f} | {sot_val:10.4f} | {m['f1_macro'] - sot_val:+7.4f}")

    print("\n=== Reproduksi Studi Ablasi Citra Penuh (8 Skenario) ===")
    df_abl_sot = pd.read_csv(TABLES_DIR / "10_ablation_roi_vs_full_image.csv").set_index("skenario")
    for sc in SCENARIOS:
        tr_f = sorted(FEATURES_FULL_IMAGE_DIR.glob(f"{sc}_*train*feature*.csv"))[0]
        te_f = sorted(FEATURES_FULL_IMAGE_DIR.glob(f"{sc}_*test*feature*.csv"))[0]
        df_tr = pd.read_csv(tr_f)
        df_te = pd.read_csv(te_f)
        df_tr["image_id"] = df_tr["image_id"].astype(str).str.strip()
        df_tr = df_tr.sort_values("image_id").reset_index(drop=True)
        X_tr = df_tr[feat_cols].values.astype(np.float32)
        y_tr = _load_y(df_tr, id_to_label)
        X_te = df_te[feat_cols].values.astype(np.float32)
        y_te = _load_y(df_te, id_to_label)
        pipe = make_stage2_pipeline(
            C=STAGE2_SVM_PARAMS["C"],
            gamma=STAGE2_SVM_PARAMS["gamma"],
            kernel=STAGE2_SVM_PARAMS["kernel"],
            probability=True,
            random_state=RANDOM_SEED,
        )
        pipe.fit(X_tr, y_tr)
        pred_te = np.argmax(pipe.predict_proba(X_te), axis=1)
        m = evaluate_stage2(y_te, pred_te)
        lbl = SCENARIO_DISPLAY_NAMES[sc]
        sot_val = float(df_abl_sot.loc[lbl, "f1_macro_citra_penuh"])
        print(f"{lbl:18s} | Test F1 (Run)={m['f1_macro']:.4f} | SOT (cuML)={sot_val:.4f} | Delta={m['f1_macro'] - sot_val:+.4f}")


if __name__ == "__main__":
    main()
