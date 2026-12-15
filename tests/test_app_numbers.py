"""Pengujian konsistensi angka aplikasi, model .npz eksak, integritas SOT, dan render Streamlit."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.utils import get_key_summary_numbers, load_table  # noqa: E402
from src.config import MODELS_DIR, SCENARIOS  # noqa: E402
from src.inference import classify_uploaded_image, load_npz_model, predict_rbf_svm  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_sot_files_unchanged_sha256():
    """Verify local SOT markdown files remain byte-identical when present."""
    tesis_path = REPO_ROOT / "docs" / "tesis.md"
    artikel_path = REPO_ROOT / "docs" / "draftartikel.md"
    if not tesis_path.exists() or not artikel_path.exists():
        pytest.skip("docs/ is gitignored and not present in public clones")
    assert _sha256(tesis_path) == "27d13f5f1381f77bdb5a6758d4d2f777d5b04c48627a3d50cb63cea06067cbec"
    assert _sha256(artikel_path) == "46a05b1c785bf529a89f79e9f068f0404a6dd9e529722cecd2d376ccf178e593"


def test_key_summary_numbers_match_sot():
    """Pastikan seluruh angka kunci aplikasi identik dengan SOT."""
    kpi = get_key_summary_numbers()

    assert kpi["total_images"] == 1069
    assert kpi["total_tidak_layak"] == 550
    assert kpi["total_layak"] == 519
    assert kpi["test_images"] == 214

    assert kpi["stage1_baseline_f1"] == pytest.approx(0.4930, abs=1e-4)
    assert kpi["stage1_clahe_f1"] == pytest.approx(0.5347, abs=1e-4)
    assert kpi["stage1_best_scenario"] == "WB+CLAHE+Retinex"
    assert kpi["stage1_best_f1"] == pytest.approx(0.5497, abs=1e-4)

    assert kpi["stage2_baseline_f1"] == pytest.approx(0.7430, abs=1e-4)
    assert kpi["stage2_clahe_f1"] == pytest.approx(0.8271, abs=1e-4)
    assert kpi["stage2_clahe_delta"] == pytest.approx(0.0841, abs=1e-4)
    assert kpi["stage2_clahe_pct"] == pytest.approx(11.32, abs=0.01)
    assert kpi["stage2_clahe_correct"] == 177
    assert kpi["stage2_baseline_correct"] == 159
    assert kpi["stage2_retinex_f1"] == pytest.approx(0.7288, abs=1e-4)

    assert kpi["ablation_full_clahe_f1"] == pytest.approx(0.8318, abs=1e-4)

    assert kpi["light_gelap_base"] == pytest.approx(0.6857, abs=1e-4)
    assert kpi["light_gelap_clahe"] == pytest.approx(0.8268, abs=1e-4)
    assert kpi["light_normal_base"] == pytest.approx(0.7141, abs=1e-4)
    assert kpi["light_normal_clahe"] == pytest.approx(0.8426, abs=1e-4)
    assert kpi["light_terang_base"] == pytest.approx(0.8166, abs=1e-4)
    assert kpi["light_terang_clahe"] == pytest.approx(0.8031, abs=1e-4)

    assert kpi["transition_improved"] == 34
    assert kpi["transition_worsened"] == 16
    assert kpi["transition_net"] == 18

    assert kpi["fi_s1_avg_glcm"] == pytest.approx(0.0086, abs=2e-4)
    assert kpi["fi_s1_avg_lbp"] == pytest.approx(0.0014, abs=2e-4)
    assert kpi["fi_s2_avg_lbp"] == pytest.approx(0.0100, abs=2e-4)
    assert kpi["fi_s2_avg_glcm"] == pytest.approx(0.0052, abs=2e-4)
    assert kpi["fi_s2_lbp_top10_total"] == 55


def test_all_eight_scenarios_stage1_and_stage2_match_sot():
    """Verifikasi seluruh 8 skenario Stage 1, Stage 2, dan Ablasi sesuai SOT."""
    expected_s1 = {
        "Baseline": 0.4930,
        "WB": 0.4900,
        "CLAHE": 0.5347,
        "Retinex": 0.5101,
        "WB+CLAHE": 0.5331,
        "WB+Retinex": 0.5084,
        "CLAHE+Retinex": 0.5483,
        "WB+CLAHE+Retinex": 0.5497,
    }
    expected_s2 = {
        "Baseline": 0.7430,
        "WB": 0.7556,
        "CLAHE": 0.8271,
        "Retinex": 0.7288,
        "WB+CLAHE": 0.7990,
        "WB+Retinex": 0.7519,
        "CLAHE+Retinex": 0.8130,
        "WB+CLAHE+Retinex": 0.8083,
    }
    expected_full = {
        "Baseline": 0.8178,
        "WB": 0.8083,
        "CLAHE": 0.8318,
        "Retinex": 0.7617,
        "WB+CLAHE": 0.8131,
        "WB+Retinex": 0.7897,
        "CLAHE+Retinex": 0.8084,
        "WB+CLAHE+Retinex": 0.8131,
    }

    df_s1 = load_table("06_stage1_test_results.csv").set_index("skenario")
    df_s2 = load_table("07_stage2_test_results.csv").set_index("skenario")
    df_ab = load_table("10_ablation_roi_vs_full_image.csv").set_index("skenario")

    for name, val in expected_s1.items():
        assert float(df_s1.loc[name, "f1_macro"]) == pytest.approx(val, abs=1e-4)
    for name, val in expected_s2.items():
        assert float(df_s2.loc[name, "f1_macro"]) == pytest.approx(val, abs=1e-4)
    for name, val in expected_full.items():
        assert float(df_ab.loc[name, "f1_macro_citra_penuh"]) == pytest.approx(val, abs=1e-4)


def test_exported_stage2_models_exact_214_match():
    """Pastikan seluruh 16 model Stage 2 (.npz) identik 214/214 terhadap SOT."""
    df_pred = load_table("13_stage2_test_predictions_all_scenarios.csv")
    df_s2 = load_table("07_stage2_test_results.csv").set_index("scenario_id")
    df_ab = load_table("10_ablation_roi_vs_full_image.csv").set_index("scenario_id")

    for scen in SCENARIOS:
        assert (MODELS_DIR / "stage1" / f"{scen}.npz").exists()

        df_f = pd.read_csv(REPO_ROOT / f"data/processed/features_roi/test_image_level_features_{scen}.csv")
        df_m = df_f.merge(df_pred, on="image_id", how="inner", suffixes=("_f", ""))
        m_roi = load_npz_model("stage2_roi", scen)
        out = predict_rbf_svm(m_roi, df_m[m_roi["feature_names"]].values)
        assert int((out["preds"] == df_m[f"pred_{scen}"].values).sum()) == 214
        assert f1_score(df_m["true_int"].values, out["preds"], average="macro") == pytest.approx(
            float(df_s2.loc[scen, "f1_macro"]), abs=1e-5
        )

        df_ff = pd.read_csv(
            REPO_ROOT / f"data/processed/features_full_image/{scen}_test_image_level_features_full_image.csv"
        )
        df_mf = df_ff.merge(df_pred[["image_id", "true_int"]], on="image_id", how="inner", suffixes=("_f", ""))
        m_full = load_npz_model("stage2_full", scen)
        out_f = predict_rbf_svm(m_full, df_mf[m_full["feature_names"]].values)
        assert f1_score(df_mf["true_int"].values, out_f["preds"], average="macro") == pytest.approx(
            float(df_ab.loc[scen, "f1_macro_citra_penuh"]), abs=1e-5
        )


def test_end_to_end_live_inference_smoke():
    """Verify live end-to-end inference pipeline (Enhancement -> SLIC -> Stage 1 -> Stage 2)."""
    rng = np.random.default_rng(42)
    dummy_img = rng.integers(30, 220, size=(280, 340, 3), dtype=np.uint8)
    for mode in ("roi", "full_image"):
        res = classify_uploaded_image(dummy_img, scenario_key="clahe_nested", pipeline_mode=mode)
        pred = res["prediction"]
        assert pred["pred_label"] in {"Habitable", "Non-Habitable"}
        assert 0.0 <= pred["prob_layak"] <= 1.0
        assert pred["prob_layak"] + pred["prob_tidak_layak"] == pytest.approx(1.0, abs=1e-6)
        assert res["enh_rgb"].shape == (250, 250, 3)
        assert res["overlay_rgb"].shape == (250, 250, 3)


def test_no_table_or_figure_numbers_in_streamlit_ui():
    """Pastikan tidak ada label 'Tabel x.x' atau 'Gambar x.x' di UI Streamlit."""
    pattern = re.compile(r"\b(Tabel|Gambar)\s+\d+\.\d+", re.IGNORECASE)
    for py_file in (REPO_ROOT / "app").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert not pattern.search(text), f"Ditemukan referensi Tabel/Gambar x.x di {py_file}"
    assert not (REPO_ROOT / "app" / "pages").exists()


def test_no_absolute_user_paths_in_code():
    """Pastikan tidak ada path absolut user lokal di src/ atau app/."""
    forbidden = "/" + "Users/" + "moel_04"
    for folder in ["src", "app"]:
        for py_file in (REPO_ROOT / folder).rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert forbidden not in content, f"Path absolut ditemukan di {py_file}"


def test_github_file_size_limit():
    """Pastikan setiap file yang akan di-commit di bawah batas 100 MB GitHub."""
    limit_bytes = 100 * 1024 * 1024
    skip_dirs = {".venv", ".git", "__pycache__", ".pytest_cache"}
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.is_file():
            assert path.stat().st_size < limit_bytes, f"File melebihi 100 MB: {path}"


def test_no_deprecated_use_container_width_and_github_link():
    """Pastikan tidak ada use_container_width lawas, tidak ada middle-dot/em-dash AI slop, dan aset ringan."""
    from app.utils import ASSETS_DIR, LINKS

    assert LINKS["github"] == "https://github.com/yullasepratiwi/house-habitability-classification"
    assert LINKS["article"] == "#"
    assert LINKS["thesis_ugm"] == "#"

    for py_file in (REPO_ROOT / "app").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "use_container_width" not in text, f"Masih ada use_container_width di {py_file}"
        assert " · " not in text, f"Masih ada middle dot ' · ' di {py_file}"
        assert "\u2014" not in text, f"Masih ada em dash '—' di {py_file}"

    for asset_name in ("hero_wall_scan.webp", "hero_lighting_bar.webp", "method_pipeline.webp"):
        asset = ASSETS_DIR / asset_name
        assert asset.exists(), f"Aset tidak ditemukan: {asset}"
        assert asset.stat().st_size < 100 * 1024, f"Aset terlalu berat (>100 KB): {asset}"

    from app.utils import TEST_PRESETS

    for preset in TEST_PRESETS:
        sample_img = ASSETS_DIR / "samples" / f"{preset['image_id']}.jpg"
        assert sample_img.exists(), f"Foto sampel uji tidak ditemukan: {sample_img}"
        assert sample_img.stat().st_size < 100 * 1024, f"Foto sampel terlalu berat: {sample_img}"

    brand_fav = ASSETS_DIR / "brand" / "png" / "favicon-64.png"
    brand_mark = ASSETS_DIR / "brand" / "svg" / "02-mark-for-light-bg.svg"
    assert brand_fav.exists() and brand_mark.exists()
    mark_svg = brand_mark.read_text(encoding="utf-8")
    assert "#18204B" in mark_svg and "#EE6E2E" in mark_svg
    assert "#2DD4BF" not in mark_svg


def test_streamlit_beranda_renders_without_error_or_raw_html():
    """Pastikan app/Beranda.py berjalan tanpa exception dan tanpa kebocoran blok HTML mentah."""
    at = AppTest.from_file(str(REPO_ROOT / "app" / "Beranda.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Exception pada app/Beranda.py: {at.exception}"

    # Pastikan tidak ada raw HTML yang bocor sebagai blok markdown non-HTML / indented code
    for md in at.markdown:
        val = md.value
        if "<div" in val or "<header" in val:
            for line in val.splitlines():
                assert not line.startswith("    "), f"Baris HTML terindentasi >=4 spasi: {line!r}"
