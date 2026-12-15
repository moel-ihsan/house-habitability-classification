"""Streamlit application for Illumination-Aware Wall ROI-Based House Habitability Classification.

Single-page four-tab interface: Live Demo, Benchmarks & Evaluation, Methodology & Features,
and Research & Citation. All reported evaluation numbers come directly from verified pipeline
outputs in outputs/tables/, and live inference uses exact exported weights in models/.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.utils import (  # noqa: E402
    BRAND_FAVICON_PATH,
    LIGHTING_EN,
    LINKS,
    PALETTE,
    TEST_PRESETS,
    all_scenario_keys,
    apply_editorial_plotly_layout,
    get_key_summary_numbers,
    get_stage1_model,
    get_stage2_model,
    inject_theme_css,
    load_asset_data_uri,
    load_brand_mark_svg,
    load_enhancement_meta_cached,
    load_table,
    load_test_features,
    render_footer,
    render_html,
    render_prediction_card,
    render_prob_bars,
    run_cached_sample_visuals,
    scenario_label,
    section_heading,
)
from src.inference import classify_feature_vector, classify_uploaded_image  # noqa: E402

st.set_page_config(
    page_title="HabitaWall | House Habitability Classification",
    page_icon=str(BRAND_FAVICON_PATH),
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_theme_css()

kpi = get_key_summary_numbers()
df_s1_test = load_table("06_stage1_test_results.csv")
df_s2_test = load_table("07_stage2_test_results.csv")
df_ablation = load_table("10_ablation_roi_vs_full_image.csv")
df_pred_all = load_table("13_stage2_test_predictions_all_scenarios.csv")
df_light_char = load_table("11_lighting_subgroup_characteristics.csv")
df_light_f1 = load_table("12_lighting_subgroup_f1_all_scenarios.csv")
df_enh_obj = load_table("02_enhancement_objective_metrics.csv")
df_split = load_table("01_dataset_split.csv")
df_fi1_sum = load_table("08_feature_importance_stage1_summary.csv")
df_fi1_det = load_table("08b_feature_importance_stage1_detail.csv")
df_fi2_sum = load_table("09_feature_importance_stage2_summary.csv")
df_fi2_det = load_table("09b_feature_importance_stage2_detail.csv")

hero_wall_uri = load_asset_data_uri("hero_wall_scan.webp")
hero_lighting_uri = load_asset_data_uri("hero_lighting_bar.webp")
method_pipeline_uri = load_asset_data_uri("method_pipeline.webp")
brand_mark_nav = load_brand_mark_svg(size=24)

SPLIT_LABEL_EN = {
    "Total Dataset": "Total Dataset",
    "Train (80%)": "Train Pool (80%)",
    "Subset A (Stage 1)": "Subset A (Stage 1)",
    "Subset B (Stage 2)": "Subset B (Stage 2)",
    "Test (20%)": "Independent Test (20%)",
}


# ==============================================================================
# HERO BENTO
# ==============================================================================
render_html(
    f"""
    <div class="hero-canvas" role="banner">
      <div class="hero-nav">
        <div class="brand-mark">{brand_mark_nav}<span class="brand-mark-text">habita<span class="accent">wall</span></span></div>
        <div class="nav-meta-list">
          <span>Universitas Gadjah Mada</span>
          <span>M.Cs. Computer Science</span>
          <span>2026</span>
        </div>
        <div class="nav-actions">
          <a class="pill-link soon-pill" href="{LINKS['article']}" title="Manuscript in preparation">Journal Article</a>
          <a class="pill-link soon-pill" href="{LINKS['thesis_ugm']}" title="Awaiting UGM ETD indexing">UGM Thesis</a>
          <a class="pill-link navy-outline" href="{LINKS['github']}" target="_blank" rel="noopener noreferrer">GitHub Repo</a>
        </div>
      </div>

      <div class="hero-split">
        <div>
          <div class="hero-h1" role="heading" aria-level="1">
            House Habitability
            <span class="sub-line">from Wall Texture</span>
          </div>
          <p class="hero-desc">
            Front-view residential habitability assessment using automated wall ROI detection
            under uncontrolled outdoor lighting.
          </p>
          <div class="hero-cta-row">
            <a class="cta-orange" href="#panel-demo">Try Live Demo</a>
            <a class="cta-arrow-box" href="#panel-demo" aria-label="Jump to demo panel">&#8600;</a>
            <a class="cta-text-link" href="#panel-demo">Explore 8 Scenarios</a>
          </div>
          <div class="hero-stack-label">Core components of the best pipeline</div>
          <div class="hero-stack-grid">
            <div class="stack-pill">CLAHE Filter</div>
            <div class="stack-pill">SLIC 500 SP</div>
            <div class="stack-pill">GLCM Texture</div>
            <div class="stack-pill">LBP Uniform</div>
            <div class="stack-pill">SVM RBF</div>
            <div class="stack-pill">Nested Split</div>
          </div>
        </div>

        <div class="bento-right">
          <div class="bento-top-row">
            <div class="bento-left-stack">
              <div class="bento-orange-main">
                <span class="bento-orange-kicker">Best Scenario: CLAHE</span>
                <div class="bento-orange-num">{kpi['stage2_clahe_f1']:.4f}</div>
                <p class="bento-orange-desc">
                  Stage 2 ROI F1-Macro (+{kpi['stage2_clahe_pct']:.2f}% over Baseline)
                </p>
              </div>
              <div class="bento-orange-sub">
                <div class="bento-sub-label">Test Accuracy</div>
                <div class="bento-sub-num">{kpi['stage2_clahe_acc'] * 100:.2f}%</div>
              </div>
            </div>

            <div class="bento-visual-wrap">
              <img class="bento-visual-img" src="{hero_wall_uri}" alt="Editorial illustration of front-view wall superpixel texture inspection and lighting correction" />
              <div class="bento-stat-col">
                <div class="navy-stat-chip">
                  <div class="navy-stat-k">Total Dataset</div>
                  <div class="navy-stat-v">{kpi['total_images']:,}</div>
                </div>
                <div class="navy-stat-chip">
                  <div class="navy-stat-k">Full-Image F1</div>
                  <div class="navy-stat-v">{kpi['ablation_full_clahe_f1']:.4f}</div>
                </div>
                <div class="navy-stat-chip">
                  <div class="navy-stat-k">ROI Features</div>
                  <div class="navy-stat-v">44</div>
                </div>
              </div>
            </div>
          </div>

          <div class="bento-bottom-card">
            <img class="bento-bottom-img" src="{hero_lighting_uri}" alt="Illustration of dark, normal, and bright outdoor house lighting conditions" />
            <div class="bento-bottom-note">
              <div class="bento-bottom-title">Low-Light Resilience</div>
              <div class="bento-bottom-text">
                Dark-subgroup F1 rises by +{kpi['light_gelap_clahe'] - kpi['light_gelap_base']:.4f} over raw images.
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
    <div id="panel-demo"></div>
    """
)


def _render_feature_diagnostics(features: dict, label_ctx: str) -> None:
    """Display extracted 44 texture/geometry features and LBP histogram."""
    section_heading(f"44-Feature Diagnostics ({label_ctx})")
    geom_keys = [
        "n_sp_total",
        "n_sp_wall_pred",
        "wall_sp_ratio",
        "wall_area_ratio_pred",
        "n_wall_components",
        "largest_component_ratio",
        "mean_wall_sp_area",
        "sp_area_wall_wmean",
    ]
    glcm_keys = [
        "glcm_contrast_wall_wmean",
        "glcm_contrast_wall_wstd",
        "glcm_homogeneity_wall_wmean",
        "glcm_homogeneity_wall_wstd",
        "glcm_energy_wall_wmean",
        "glcm_energy_wall_wstd",
        "glcm_entropy_wall_wmean",
        "glcm_entropy_wall_wstd",
    ]
    lbp_keys = [f"lbp_bin_{i}_wall_wmean" for i in range(18)]

    c_left, c_right = st.columns([1.05, 1.2])
    with c_left:
        rows = []
        for k in geom_keys:
            if k in features:
                rows.append({"Group": "ROI Geometry", "Feature": k, "Value": round(float(features[k]), 5)})
        for k in glcm_keys:
            if k in features:
                rows.append({"Group": "GLCM", "Feature": k, "Value": round(float(features[k]), 5)})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=320)

    with c_right:
        st.markdown("**18-Bin Uniform LBP Distribution (Area-Weighted)**")
        lbp_vals = [float(features.get(k, 0.0)) for k in lbp_keys]
        fig_lbp = go.Figure(
            go.Bar(
                x=[f"Bin {i}" for i in range(18)],
                y=lbp_vals,
                marker_color=PALETTE["steel"],
                hovertemplate="%{x}: %{y:.4f}<extra></extra>",
            )
        )
        fig_lbp.update_layout(
            xaxis_title="Uniform LBP Bin (P=16, R=1)",
            yaxis_title="Proportion",
        )
        apply_editorial_plotly_layout(fig_lbp, height=295)
        st.plotly_chart(fig_lbp, width="stretch", theme=None, config={"displayModeBar": False})


# ==============================================================================
# 4 MAIN TABS
# ==============================================================================
tab_demo, tab_bench, tab_method, tab_research = st.tabs(
    [
        "Live Demo",
        "Benchmarks & Evaluation",
        "Methodology & Features",
        "Research & Citation",
    ]
)


# ==============================================================================
# TAB 1: LIVE DEMO
# ==============================================================================
with tab_demo:
    scenario_keys = all_scenario_keys()
    default_scen_idx = scenario_keys.index("clahe_nested")

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.3, 1.15, 0.75, 1.45])
    with ctrl1:
        pipeline_label = st.selectbox(
            "Pipeline Mode",
            options=["Two-Stage ROI (Stage 1 to Stage 2)", "Full-Image Ablation (No Wall Mask)"],
            index=0,
            key="demo_pipeline_mode",
        )
        pipeline_mode = "roi" if pipeline_label.startswith("Two-Stage") else "full_image"
    with ctrl2:
        selected_scenario = st.selectbox(
            "Enhancement Scenario",
            options=scenario_keys,
            index=default_scen_idx,
            format_func=scenario_label,
            key="demo_scenario",
        )
    with ctrl3:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        show_diag = st.toggle("Diagnostics", value=False, key="demo_diag_toggle")
    with ctrl4:
        if pipeline_mode == "roi":
            ref_f1 = float(df_s2_test.loc[df_s2_test["scenario_id"] == selected_scenario, "f1_macro"].iloc[0])
            mode_short = "Two-Stage ROI"
        else:
            ref_f1 = float(
                df_ablation.loc[df_ablation["scenario_id"] == selected_scenario, "f1_macro_citra_penuh"].iloc[0]
            )
            mode_short = "Full-Image"
        render_html(
            f"""
            <div class="model-summary-chip">
              <strong>{scenario_label(selected_scenario)}</strong> ({mode_short})<br/>
              Test F1-Macro <strong>{ref_f1:.4f}</strong>, SVM RBF, 44 dims
            </div>
            """
        )

    section_heading("Select Test Input")
    if "active_preset_key" not in st.session_state:
        st.session_state["active_preset_key"] = TEST_PRESETS[0]["key"]
    if "input_source" not in st.session_state:
        st.session_state["input_source"] = "preset"
    if "last_upload_sig" not in st.session_state:
        st.session_state["last_upload_sig"] = None

    in_left, in_right = st.columns([1.05, 1.35], gap="large")

    with in_left:
        st.markdown("**Upload a house photo (live Stage 1 and Stage 2 inference)**")
        uploaded_file = st.file_uploader(
            "Upload a front-view house photo (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
            key="live_house_uploader",
        )
        cur_sig = (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
        if cur_sig != st.session_state["last_upload_sig"]:
            st.session_state["last_upload_sig"] = cur_sig
            st.session_state["input_source"] = "upload" if cur_sig is not None else "preset"
        elif cur_sig is None and st.session_state["input_source"] == "upload":
            st.session_state["input_source"] = "preset"

        run_baseline_cmp = st.checkbox(
            "Compare against Baseline on the same photo",
            value=True,
            key="cmp_baseline_chk",
        )
        if uploaded_file is not None and st.session_state["input_source"] != "upload":
            if st.button(
                f"Switch back to uploaded photo ({uploaded_file.name})",
                key="btn_reuse_upload",
                type="secondary",
                width="stretch",
            ):
                st.session_state["input_source"] = "upload"
                st.rerun()
        st.caption("Uploaded photos are processed in memory for this session only and are never saved")

    with in_right:
        st.markdown("**Or test 6 representative samples from the 214 held-out test set**")
        for row_idx in range(0, 6, 2):
            p_cols = st.columns(2)
            for col_idx, preset in enumerate(TEST_PRESETS[row_idx : row_idx + 2]):
                with p_cols[col_idx]:
                    is_sel = (
                        st.session_state["input_source"] == "preset"
                        and st.session_state["active_preset_key"] == preset["key"]
                    )
                    if st.button(
                        preset["label"],
                        key=f"preset_btn_{preset['key']}",
                        type="primary" if is_sel else "secondary",
                        width="stretch",
                    ):
                        st.session_state["active_preset_key"] = preset["key"]
                        st.session_state["input_source"] = "preset"
                        st.rerun()

        st.caption("Click any sample button at any time to replace the preview below")

    # --------------------------------------------------------------------------
    # UNIFIED RESULT PANEL (LAST ACTION WINS)
    # --------------------------------------------------------------------------
    if st.session_state["input_source"] == "upload" and uploaded_file is not None:
        section_heading("Uploaded Photo Prediction")
        try:
            raw_pil = Image.open(io.BytesIO(uploaded_file.getvalue()))
            img_pil = ImageOps.exif_transpose(raw_pil).convert("RGB")
            img_rgb = np.array(img_pil)
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("The uploaded file could not be decoded as an image. Please provide a valid JPG, PNG, or WEBP file.")
            img_rgb = None

        if img_rgb is not None:
            with st.spinner(
                f"Running {mode_short} ({scenario_label(selected_scenario)}): "
                "enhancement, SLIC segmentation, wall ROI detection, and Stage 2 classification..."
            ):
                meta = load_enhancement_meta_cached()
                s1_model = get_stage1_model(selected_scenario) if pipeline_mode == "roi" else None
                s2_model = get_stage2_model(selected_scenario, pipeline_mode)
                live_res = classify_uploaded_image(
                    image_rgb=img_rgb,
                    scenario_key=selected_scenario,
                    pipeline_mode=pipeline_mode,
                    stage1_model=s1_model,
                    stage2_model=s2_model,
                    meta=meta,
                )

                base_res = None
                if run_baseline_cmp and selected_scenario != "baseline_nested":
                    s1_base = get_stage1_model("baseline_nested") if pipeline_mode == "roi" else None
                    s2_base = get_stage2_model("baseline_nested", pipeline_mode)
                    base_res = classify_uploaded_image(
                        image_rgb=img_rgb,
                        scenario_key="baseline_nested",
                        pipeline_mode=pipeline_mode,
                        stage1_model=s1_base,
                        stage2_model=s2_base,
                        meta=meta,
                    )

            pred = live_res["prediction"]
            qm = live_res["quality_metrics"]
            s1s = live_res["stage1_summary"]
            tm = live_res["timings"]

            render_prediction_card(
                pred,
                model_caption=(
                    f"{mode_short}, scenario {scenario_label(selected_scenario)}, "
                    f"initial lighting {qm['lighting_group']} (L* {qm['mean_L_orig']:.1f}), "
                    f"{tm['total_s']:.2f}s"
                ),
            )

            if pipeline_mode == "roi" and s1s["no_wall_detected"]:
                st.warning(
                    "Stage 1 detected no dominant wall superpixels in this image. "
                    "Try a clearer front-view wall photo or switch to Full-Image Ablation mode."
                )

            render_prob_bars(pred["prob_layak"], pred["prob_tidak_layak"])

            section_heading("Visual Pipeline Stages")
            v1, v2, v3 = st.columns(3)
            with v1:
                st.image(
                    live_res["orig_rgb"],
                    caption=f"1. Input 250x250, L* {qm['mean_L_orig']:.1f} ({qm['lighting_group']})",
                    width="stretch",
                )
            with v2:
                st.image(
                    live_res["enh_rgb"],
                    caption=(
                        f"2. {scenario_label(selected_scenario)}, "
                        f"L* {qm['mean_L_enh']:.1f}, SD {qm['SD']:.1f}, SSIM {qm['SSIM']:.3f}"
                    ),
                    width="stretch",
                )
            with v3:
                if pipeline_mode == "roi":
                    ov_cap = (
                        f"3. Stage 1 Wall ROI: {s1s['n_sp_wall']}/{s1s['n_sp_total']} SP "
                        f"({s1s['wall_area_ratio'] * 100:.1f}% area)"
                    )
                else:
                    ov_cap = f"3. Full-Image SLIC: {s1s['n_sp_total']} superpixels (100% area)"
                st.image(live_res["overlay_rgb"], caption=ov_cap, width="stretch")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Entropy (IE)", f"{qm['IE']:.3f}")
            m2.metric("Contrast (SD)", f"{qm['SD']:.2f}")
            m3.metric("PSNR (dB)", "Inf" if not np.isfinite(qm["PSNR"]) else f"{qm['PSNR']:.2f}")
            m4.metric("SSIM", f"{qm['SSIM']:.4f}")
            m5.metric("Wall Area Ratio", f"{s1s['wall_area_ratio'] * 100:.1f}%")

            if base_res is not None:
                bp = base_res["prediction"]
                b_s1 = base_res["stage1_summary"]
                section_heading(f"Direct Comparison: Baseline vs {scenario_label(selected_scenario)}")
                cmp_df = pd.DataFrame(
                    [
                        {
                            "Scenario": "Baseline (no enhancement)",
                            "Stage 2 Prediction": bp["pred_label"],
                            "P(Habitable)": f"{bp['prob_layak'] * 100:.2f}%",
                            "Confidence": f"{bp['confidence'] * 100:.2f}%",
                            "Margin": f"{bp['margin'] * 100:.2f}%",
                            "Wall SPs": f"{b_s1['n_sp_wall']}/{b_s1['n_sp_total']}",
                        },
                        {
                            "Scenario": f"{scenario_label(selected_scenario)} (active)",
                            "Stage 2 Prediction": pred["pred_label"],
                            "P(Habitable)": f"{pred['prob_layak'] * 100:.2f}%",
                            "Confidence": f"{pred['confidence'] * 100:.2f}%",
                            "Margin": f"{pred['margin'] * 100:.2f}%",
                            "Wall SPs": f"{s1s['n_sp_wall']}/{s1s['n_sp_total']}",
                        },
                    ]
                )
                st.dataframe(cmp_df, width="stretch", hide_index=True)

            if show_diag:
                _render_feature_diagnostics(live_res["features"], scenario_label(selected_scenario))

    else:
        active_preset = next(
            p for p in TEST_PRESETS if p["key"] == st.session_state["active_preset_key"]
        )
        section_heading(f"Held-Out Sample Prediction (#{active_preset['image_id']})")
        render_html(
            f'<div class="butter-note"><strong>{active_preset["label"]}:</strong> {active_preset["desc"]}</div>'
        )

        df_feat_active = load_test_features(selected_scenario, pipeline_mode)
        row_feat = df_feat_active[df_feat_active["image_id"] == active_preset["image_id"]].iloc[0].to_dict()
        row_meta = df_pred_all[df_pred_all["image_id"] == active_preset["image_id"]].iloc[0]
        gt_label = "Habitable" if int(row_meta["true_int"]) == 1 else "Non-Habitable"
        light_en = LIGHTING_EN.get(str(row_meta["kelompok"]), str(row_meta["kelompok"]))

        s2_preset_model = get_stage2_model(selected_scenario, pipeline_mode)
        preset_pred = classify_feature_vector(row_feat, s2_preset_model)

        render_prediction_card(
            preset_pred,
            model_caption=(
                f"{mode_short}, scenario {scenario_label(selected_scenario)}, "
                f"{light_en} lighting (L* {row_meta['mean_L_star']:.2f})"
            ),
            ground_truth_text=gt_label,
        )

        sample_vis = run_cached_sample_visuals(
            int(active_preset["image_id"]),
            selected_scenario,
            pipeline_mode,
        )
        if sample_vis is not None:
            qm = sample_vis["quality_metrics"]
            s1s = sample_vis["stage1_summary"]
            section_heading("Sample Visual Pipeline Stages")
            sv1, sv2, sv3 = st.columns(3)
            with sv1:
                st.image(
                    sample_vis["orig_rgb"],
                    caption=f"1. Original 250x250, L* {qm['mean_L_orig']:.1f} ({qm['lighting_group']})",
                    width="stretch",
                )
            with sv2:
                st.image(
                    sample_vis["enh_rgb"],
                    caption=(
                        f"2. {scenario_label(selected_scenario)}, "
                        f"L* {qm['mean_L_enh']:.1f}, SD {qm['SD']:.1f}, SSIM {qm['SSIM']:.3f}"
                    ),
                    width="stretch",
                )
            with sv3:
                if pipeline_mode == "roi":
                    ov_cap = (
                        f"3. Stage 1 Wall ROI: {s1s['n_sp_wall']}/{s1s['n_sp_total']} SP "
                        f"({s1s['wall_area_ratio'] * 100:.1f}% area)"
                    )
                else:
                    ov_cap = f"3. Full-Image SLIC: {s1s['n_sp_total']} superpixels (100% area)"
                st.image(sample_vis["overlay_rgb"], caption=ov_cap, width="stretch")

            sm1, sm2, sm3, sm4, sm5 = st.columns(5)
            sm1.metric("Entropy (IE)", f"{qm['IE']:.3f}")
            sm2.metric("Contrast (SD)", f"{qm['SD']:.2f}")
            sm3.metric("PSNR (dB)", "Inf" if not np.isfinite(qm["PSNR"]) else f"{qm['PSNR']:.2f}")
            sm4.metric("SSIM", f"{qm['SSIM']:.4f}")
            sm5.metric("Wall Area Ratio", f"{float(row_feat['wall_area_ratio_pred']) * 100:.1f}%")

        pr_left, pr_right = st.columns([1.0, 1.35], gap="large")
        with pr_left:
            st.markdown("**Class Probability Distribution**")
            render_prob_bars(preset_pred["prob_layak"], preset_pred["prob_tidak_layak"])
            st.caption(
                f"Detected ROI ({scenario_label(selected_scenario)}): "
                f"{int(row_feat['n_sp_wall_pred'])}/{int(row_feat['n_sp_total'])} superpixels "
                f"({float(row_feat['wall_area_ratio_pred']) * 100:.1f}% of image area)"
            )
        with pr_right:
            st.markdown("**Cross-Scenario Predictions (All 8 Setups)**")
            cross_rows = []
            for sk in scenario_keys:
                df_sk = load_test_features(sk, pipeline_mode)
                rf = df_sk[df_sk["image_id"] == active_preset["image_id"]].iloc[0].to_dict()
                res_sk = classify_feature_vector(rf, get_stage2_model(sk, pipeline_mode))
                status = "Correct" if res_sk["pred_int"] == int(row_meta["true_int"]) else "Incorrect"
                cross_rows.append(
                    {
                        "Scenario": scenario_label(sk),
                        "Prediction": res_sk["pred_label"],
                        "P(Habitable)": f"{res_sk['prob_layak'] * 100:.1f}%",
                        "Margin": f"{res_sk['margin'] * 100:.1f}%",
                        "Outcome": status,
                    }
                )
            st.dataframe(pd.DataFrame(cross_rows), width="stretch", hide_index=True, height=318)

        if show_diag:
            _render_feature_diagnostics(
                row_feat, f"{scenario_label(selected_scenario)}, #{active_preset['image_id']}"
            )

    with st.expander("Explore All 214 Held-Out Test Predictions & Export CSV", expanded=False):
        bf1, bf2, bf3 = st.columns(3)
        with bf1:
            filt_light = st.multiselect(
                "Lighting Subgroup (L*)",
                options=["Dark", "Normal", "Bright"],
                default=["Dark", "Normal", "Bright"],
                key="batch_light_filter",
            )
        with bf2:
            filt_actual = st.multiselect(
                "Ground Truth Class",
                options=["Habitable", "Non-Habitable"],
                default=["Habitable", "Non-Habitable"],
                key="batch_actual_filter",
            )
        with bf3:
            filt_status = st.selectbox(
                "CLAHE vs Baseline Transition",
                options=[
                    "All images",
                    "Fixed by CLAHE (Baseline wrong, CLAHE right)",
                    "Regressed by CLAHE (Baseline right, CLAHE wrong)",
                    "Both correct",
                    "Both incorrect",
                ],
                key="batch_status_filter",
            )

        df_sub = df_pred_all.copy()
        df_sub["light_en"] = df_sub["kelompok"].map(LIGHTING_EN)
        df_sub["label_en"] = df_sub["label"].map({"layak": "Habitable", "tidak_layak": "Non-Habitable"})
        df_sub = df_sub[df_sub["light_en"].isin(filt_light) & df_sub["label_en"].isin(filt_actual)]

        if filt_status.startswith("Fixed"):
            df_sub = df_sub[
                (df_sub["pred_baseline_nested"] != df_sub["true_int"])
                & (df_sub["pred_clahe_nested"] == df_sub["true_int"])
            ]
        elif filt_status.startswith("Regressed"):
            df_sub = df_sub[
                (df_sub["pred_baseline_nested"] == df_sub["true_int"])
                & (df_sub["pred_clahe_nested"] != df_sub["true_int"])
            ]
        elif filt_status == "Both correct":
            df_sub = df_sub[
                (df_sub["pred_baseline_nested"] == df_sub["true_int"])
                & (df_sub["pred_clahe_nested"] == df_sub["true_int"])
            ]
        elif filt_status == "Both incorrect":
            df_sub = df_sub[
                (df_sub["pred_baseline_nested"] != df_sub["true_int"])
                & (df_sub["pred_clahe_nested"] != df_sub["true_int"])
            ]

        disp_batch = pd.DataFrame(
            {
                "Image ID": df_sub["image_id"],
                "Ground Truth": df_sub["label_en"],
                "Mean L*": df_sub["mean_L_star"].round(2),
                "Lighting": df_sub["light_en"],
                "Baseline": df_sub["pred_baseline_nested"].map({1: "Habitable", 0: "Non-Habitable"}),
                "CLAHE": df_sub["pred_clahe_nested"].map({1: "Habitable", 0: "Non-Habitable"}),
                "CLAHE+Retinex": df_sub["pred_clahe_retinex_nested"].map({1: "Habitable", 0: "Non-Habitable"}),
                "Retinex": df_sub["pred_retinex_nested"].map({1: "Habitable", 0: "Non-Habitable"}),
            }
        )
        st.caption(f"Showing {len(disp_batch)} of 214 test images")
        st.dataframe(disp_batch, width="stretch", hide_index=True, height=320)
        st.download_button(
            "Download Filtered Predictions (CSV)",
            data=disp_batch.to_csv(index=False).encode("utf-8"),
            file_name="held_out_214_test_predictions.csv",
            mime="text/csv",
            key="dl_batch_csv",
        )


# ==============================================================================
# TAB 2: BENCHMARKS & EVALUATION
# ==============================================================================
with tab_bench:
    section_heading("Held-Out Test Evaluation (N = 214, Strictly Leakage-Free)")

    view_mode = st.segmented_control(
        "Evaluation Table",
        options=["Two-Stage ROI (Primary)", "ROI vs Full-Image Ablation"],
        default="Two-Stage ROI (Primary)",
        label_visibility="collapsed",
        key="bench_view_mode",
    )
    if view_mode is None:
        view_mode = "Two-Stage ROI (Primary)"

    render_html(
        f"""
        <div class="orange-banner">
          <strong>Key Finding:</strong> CLAHE achieves the highest Stage 2 ROI F1-Macro at
          <strong>{kpi['stage2_clahe_f1']:.4f}</strong> (+{kpi['stage2_clahe_delta']:.4f} or
          +{kpi['stage2_clahe_pct']:.2f}% over Baseline {kpi['stage2_baseline_f1']:.4f},
          {kpi['stage2_clahe_correct']}/214 vs {kpi['stage2_baseline_correct']}/214 correct).
          Retinex alone reduces performance to <strong>{kpi['stage2_retinex_f1']:.4f}</strong>.
        </div>
        """
    )

    if view_mode.startswith("Two-Stage"):
        df_s2_disp = (
            df_s2_test[
                [
                    "rank_stage2",
                    "skenario",
                    "f1_macro_stage1",
                    "cv_f1_macro",
                    "f1_macro",
                    "gap_cv_minus_test",
                    "accuracy",
                    "n_correct",
                    "delta_f1_macro",
                ]
            ]
            .sort_values("rank_stage2")
            .rename(
                columns={
                    "rank_stage2": "Rank",
                    "skenario": "Scenario",
                    "f1_macro_stage1": "Stage 1 F1",
                    "cv_f1_macro": "CV F1",
                    "f1_macro": "Test F1",
                    "gap_cv_minus_test": "Gap",
                    "accuracy": "Accuracy",
                    "n_correct": "Correct (/214)",
                    "delta_f1_macro": "Delta",
                }
            )
        )
        st.dataframe(
            df_s2_disp.style.format(
                {
                    "Stage 1 F1": "{:.4f}",
                    "CV F1": "{:.4f}",
                    "Test F1": "{:.4f}",
                    "Gap": "{:+.4f}",
                    "Accuracy": "{:.4f}",
                    "Delta": "{:+.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download Stage 2 ROI Benchmark (CSV)",
            data=df_s2_test.to_csv(index=False).encode("utf-8"),
            file_name="stage2_roi_test_benchmark.csv",
            mime="text/csv",
            key="dl_s2_csv",
        )
    else:
        df_abl_disp = df_ablation.rename(
            columns={
                "skenario": "Scenario",
                "f1_macro_roi_dinding": "Two-Stage ROI F1",
                "f1_macro_citra_penuh": "Full-Image F1",
                "delta_citra_penuh_minus_roi": "Delta (Full - ROI)",
            }
        )[["Scenario", "Two-Stage ROI F1", "Full-Image F1", "Delta (Full - ROI)"]]
        st.dataframe(
            df_abl_disp.style.format(
                {
                    "Two-Stage ROI F1": "{:.4f}",
                    "Full-Image F1": "{:.4f}",
                    "Delta (Full - ROI)": "{:+.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download ROI vs Full-Image Ablation (CSV)",
            data=df_ablation.to_csv(index=False).encode("utf-8"),
            file_name="ablation_roi_vs_full_image.csv",
            mime="text/csv",
            key="dl_abl_csv",
        )

    section_heading("Stage 1 vs Stage 2 and Full-Image Ablation")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        st.markdown("**Stage 1 vs Stage 2 Test F1-Macro (8 Scenarios)**")
        fig_s12 = go.Figure()
        fig_s12.add_trace(
            go.Bar(
                name="Stage 1 (Wall Detection)",
                x=df_s2_test["skenario"],
                y=df_s2_test["f1_macro_stage1"],
                marker_color=PALETTE["steel"],
                text=df_s2_test["f1_macro_stage1"].map(lambda v: f"{v:.3f}"),
                textposition="outside",
            )
        )
        fig_s12.add_trace(
            go.Bar(
                name="Stage 2 (Habitability)",
                x=df_s2_test["skenario"],
                y=df_s2_test["f1_macro"],
                marker_color=PALETTE["orange"],
                text=df_s2_test["f1_macro"].map(lambda v: f"{v:.4f}"),
                textposition="outside",
            )
        )
        fig_s12.update_layout(
            barmode="group",
            yaxis=dict(range=[0.40, 0.95], title="F1-Macro"),
            xaxis_tickangle=-25,
        )
        apply_editorial_plotly_layout(fig_s12, height=380)
        st.plotly_chart(fig_s12, width="stretch", theme=None, config={"displayModeBar": False})

    with g2:
        st.markdown("**Two-Stage ROI vs Full-Image (Full-Image higher in 7/8)**")
        fig_abl = go.Figure()
        fig_abl.add_trace(
            go.Bar(
                name="Two-Stage Wall ROI",
                x=df_ablation["skenario"],
                y=df_ablation["f1_macro_roi_dinding"],
                marker_color=PALETTE["orange"],
                text=df_ablation["f1_macro_roi_dinding"].map(lambda v: f"{v:.4f}"),
                textposition="outside",
            )
        )
        fig_abl.add_trace(
            go.Bar(
                name="Full-Image Ablation",
                x=df_ablation["skenario"],
                y=df_ablation["f1_macro_citra_penuh"],
                marker_color=PALETTE["navy"],
                text=df_ablation["f1_macro_citra_penuh"].map(lambda v: f"{v:.4f}"),
                textposition="outside",
            )
        )
        fig_abl.update_layout(
            barmode="group",
            yaxis=dict(range=[0.68, 0.91], title="Test F1-Macro"),
            xaxis_tickangle=-25,
        )
        apply_editorial_plotly_layout(fig_abl, height=380)
        st.plotly_chart(fig_abl, width="stretch", theme=None, config={"displayModeBar": False})

    section_heading("CIELAB Brightness (L*) Subgroup Analysis")
    lc1, lc2, lc3, lc4 = st.columns(4)
    lc1.metric(
        "Dark (n=72)",
        f"{kpi['light_gelap_clahe']:.4f}",
        f"{kpi['light_gelap_clahe'] - kpi['light_gelap_base']:+.4f} vs Baseline",
    )
    lc2.metric(
        "Normal (n=70)",
        f"{kpi['light_normal_clahe']:.4f}",
        f"{kpi['light_normal_clahe'] - kpi['light_normal_base']:+.4f} vs Baseline",
    )
    lc3.metric(
        "Bright (n=72)",
        f"{kpi['light_terang_clahe']:.4f}",
        f"{kpi['light_terang_clahe'] - kpi['light_terang_base']:+.4f} vs Baseline",
    )
    lc4.metric(
        "Baseline to CLAHE",
        f"+{kpi['transition_net']} net",
        f"{kpi['transition_improved']} fixed, {kpi['transition_worsened']} regressed",
    )

    st.markdown("**Stage 2 Test F1-Macro Across Dark, Normal, and Bright Subgroups**")
    df_l_groups = df_light_f1[df_light_f1["kelompok"].isin(["Gelap", "Normal", "Terang"])].copy()
    df_l_groups["group_en"] = df_l_groups["kelompok"].map(LIGHTING_EN)
    scen_cols = ["Baseline", "WB", "CLAHE", "Retinex", "WB+CLAHE", "WB+Retinex", "CLAHE+Retinex", "WB+CLAHE+Retinex"]
    fig_light = go.Figure()
    group_styles = {
        "Dark": (PALETTE["orange_dark"], "solid"),
        "Normal": (PALETTE["fit"], "solid"),
        "Bright": (PALETTE["steel"], "dash"),
    }
    for _, r in df_l_groups.iterrows():
        grp = r["group_en"]
        col, dash = group_styles[grp]
        fig_light.add_trace(
            go.Scatter(
                x=scen_cols,
                y=[float(r[c]) for c in scen_cols],
                mode="lines+markers",
                name=f"{grp} (n={int(r['jumlah_citra'])})",
                line=dict(color=col, width=2.8, dash=dash),
                marker=dict(size=8),
            )
        )
    fig_light.update_layout(
        yaxis=dict(range=[0.60, 0.90], title="F1-Macro"),
        xaxis_tickangle=-20,
    )
    apply_editorial_plotly_layout(fig_light, height=350)
    st.plotly_chart(fig_light, width="stretch", theme=None, config={"displayModeBar": False})

    df_light_disp = df_light_f1.copy()
    df_light_disp["kelompok"] = df_light_disp["kelompok"].map(LIGHTING_EN)
    st.dataframe(
        df_light_disp.rename(
            columns={
                "kelompok": "Subgroup",
                "jumlah_citra": "Images",
                "selisih_clahe_vs_baseline": "CLAHE - Baseline",
            }
        ).style.format({c: "{:.4f}" for c in scen_cols + ["CLAHE - Baseline"]}),
        width="stretch",
        hide_index=True,
    )

    section_heading("Objective Image Quality Metrics (Enhancement)")
    st.dataframe(
        df_enh_obj.rename(
            columns={
                "skenario": "Scenario",
                "IE": "Entropy (IE)",
                "SD": "Contrast (SD)",
                "AG": "Sharpness (AG)",
                "PSNR": "PSNR (dB)",
                "SSIM": "SSIM",
                "fitness_balanced": "Fitness Score",
            }
        ).style.format(
            {
                "Entropy (IE)": "{:.4f}",
                "Contrast (SD)": "{:.2f}",
                "Sharpness (AG)": "{:.2f}",
                "PSNR (dB)": "{:.2f}",
                "SSIM": "{:.4f}",
                "Fitness Score": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download Enhancement Quality Metrics (CSV)",
        data=df_enh_obj.to_csv(index=False).encode("utf-8"),
        file_name="enhancement_objective_metrics.csv",
        mime="text/csv",
        key="dl_enh_csv",
    )


# ==============================================================================
# TAB 3: METHODOLOGY & FEATURES
# ==============================================================================
with tab_method:
    section_heading("Two-Stage Architecture and Leakage-Free Nested Split")
    render_html(
        f"""
        <div style="background:#FFFFFF;border:1px solid #CFDCEB;border-radius:16px;padding:14px;margin-bottom:16px;">
          <img src="{method_pipeline_uri}" alt="Two-stage pipeline illustration: house input, superpixel segmentation, texture feature histogram, and habitability classification" style="width:100%;max-height:260px;object-fit:contain;border-radius:10px;display:block;" />
        </div>
        """
    )

    m_left, m_right = st.columns([1.2, 1.0], gap="large")
    with m_left:
        render_html(
            """
            <div class="slide-card-wrap">
              <div class="slide-card-tab">Locked Pipeline Configuration (Seed 42)</div>
              <div class="slide-card-body">
                <p><strong>1. On-the-Fly Enhancement:</strong> Eight lighting configurations (Baseline, Gray-World White Balance, CLAHE with Bilateral Filtering, MSRCR Retinex, and their combinations) are applied identically across training and testing.</p>
                <p><strong>2. SLIC Segmentation:</strong> Each 250x250 image is segmented with locked settings <code>n_segments=500</code>, <code>compactness=20</code>, <code>sigma=1.0</code>, and majority voting threshold <code>0.45</code> (mIoU 0.8305, Dice 0.9053 on Subset A).</p>
                <p><strong>3. Stage 1 (Wall ROI Detection):</strong> An RBF SVM (<code>C=20</code>, <code>gamma=0.1</code>) trains on <strong>Subset A (641 images)</strong> using 23 superpixel features (4 GLCM, 18 uniform LBP bins, and superpixel area).</p>
                <p><strong>4. Stage 2 (Habitability Classification):</strong> Predicted wall superpixels aggregate into 44 image-level features (16 ROI geometry, 8 area-weighted GLCM, 18 area-weighted LBP, 2 area statistics) classified by an RBF SVM (<code>C=10</code>, <code>gamma=0.01</code>, Platt calibration) trained on <strong>Subset B (214 images)</strong> and tested on <strong>214 independent images</strong>.</p>
              </div>
            </div>
            """
        )
    with m_right:
        df_split_en = df_split[["kelompok_data", "jumlah_citra", "tidak_layak", "layak"]].copy()
        df_split_en["kelompok_data"] = df_split_en["kelompok_data"].map(lambda x: SPLIT_LABEL_EN.get(x, x))
        st.dataframe(
            df_split_en.rename(
                columns={
                    "kelompok_data": "Partition",
                    "jumlah_citra": "Total",
                    "tidak_layak": "Non-Habitable",
                    "layak": "Habitable",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        df_lc_en = df_light_char[["kelompok", "rentang_L_star", "rata_rata_L_star", "jumlah_citra"]].copy()
        df_lc_en["kelompok"] = df_lc_en["kelompok"].map(LIGHTING_EN)
        st.dataframe(
            df_lc_en.rename(
                columns={
                    "kelompok": "L* Subgroup",
                    "rentang_L_star": "L* Range",
                    "rata_rata_L_star": "Mean L*",
                    "jumlah_citra": "Images",
                }
            ).style.format({"Mean L*": "{:.2f}"}),
            width="stretch",
            hide_index=True,
        )

    section_heading("Permutation Feature Importance: GLCM to LBP Shift")
    fi_k1, fi_k2, fi_k3, fi_k4 = st.columns(4)
    fi_k1.metric("Stage 1 Avg GLCM", f"{kpi['fi_s1_avg_glcm']:.4f}", "Leads Stage 1", delta_color="off")
    fi_k2.metric("Stage 1 Avg LBP", f"{kpi['fi_s1_avg_lbp']:.4f}", "Secondary Stage 1", delta_color="off")
    fi_k3.metric("Stage 2 Avg LBP", f"{kpi['fi_s2_avg_lbp']:.4f}", "Leads Stage 2", delta_color="off")
    fi_k4.metric("Stage 2 Top-10 LBP", f"{kpi['fi_s2_lbp_top10_total']} / 80", "#1 in 8/8 setups", delta_color="off")

    fi_c1, fi_c2, fi_c3 = st.columns([1.2, 1.0, 1.0])
    with fi_c1:
        fi_stage = st.segmented_control(
            "Pipeline Stage",
            options=["Stage 2 (44 features)", "Stage 1 (23 features)"],
            default="Stage 2 (44 features)",
            key="fi_stage_sel",
        )
        if fi_stage is None:
            fi_stage = "Stage 2 (44 features)"
    with fi_c2:
        fi_scen_opts = df_fi2_det["skenario"].unique().tolist()
        fi_scen = st.selectbox(
            "Scenario",
            options=fi_scen_opts,
            index=fi_scen_opts.index("CLAHE") if "CLAHE" in fi_scen_opts else 0,
            key="fi_scen_sel",
        )
    with fi_c3:
        top_n = st.slider("Top-N Features", min_value=5, max_value=20, value=10, key="fi_topn")

    is_stage2_fi = fi_stage.startswith("Stage 2")
    df_fi_src = df_fi2_det if is_stage2_fi else df_fi1_det
    df_fi_sub = (
        df_fi_src[df_fi_src["skenario"] == fi_scen]
        .sort_values("importance_mean", ascending=False)
        .head(top_n)
        .iloc[::-1]
    )

    def _feat_color(name: str) -> str:
        low = name.lower()
        if "lbp" in low:
            return PALETTE["orange"]
        if "glcm" in low:
            return PALETTE["steel"]
        return PALETTE["fit"]

    st.markdown(f"**Top-{top_n} Permutation Importance in {'Stage 2' if is_stage2_fi else 'Stage 1'} ({fi_scen})**")
    fig_fi = go.Figure(
        go.Bar(
            x=df_fi_sub["importance_mean"],
            y=df_fi_sub["feature"],
            orientation="h",
            error_x=dict(type="data", array=df_fi_sub["importance_std"], color=PALETTE["ink_muted"]),
            marker_color=[_feat_color(f) for f in df_fi_sub["feature"]],
            hovertemplate="%{y}: %{x:.5f}<extra></extra>",
        )
    )
    fig_fi.update_layout(
        xaxis_title="Mean F1-Macro Drop Under Permutation",
        yaxis_title="",
    )
    apply_editorial_plotly_layout(fig_fi, height=max(320, top_n * 24 + 76))
    st.plotly_chart(fig_fi, width="stretch", theme=None, config={"displayModeBar": False})
    st.caption("Bar colors: orange = LBP, steel blue = GLCM, green = ROI geometry and area")

    section_heading("Feature Group Contribution Across All 8 Scenarios")
    c_fi1, c_fi2 = st.columns(2, gap="large")
    with c_fi1:
        st.markdown("**Stage 1: Wall Superpixel Detection**")
        st.dataframe(
            df_fi1_sum[["skenario", "glcm_top10", "lbp_top10", "avg_glcm", "avg_lbp", "peringkat_1"]]
            .rename(
                columns={
                    "skenario": "Scenario",
                    "glcm_top10": "GLCM",
                    "lbp_top10": "LBP",
                    "avg_glcm": "Avg GLCM",
                    "avg_lbp": "Avg LBP",
                    "peringkat_1": "Rank #1 Feature",
                }
            )
            .style.format({"Avg GLCM": "{:.4f}", "Avg LBP": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )
    with c_fi2:
        st.markdown("**Stage 2: Habitability Classification**")
        st.dataframe(
            df_fi2_sum[["skenario", "lbp_top10", "glcm_top10", "avg_lbp", "avg_glcm", "peringkat_1"]]
            .rename(
                columns={
                    "skenario": "Scenario",
                    "lbp_top10": "LBP",
                    "glcm_top10": "GLCM",
                    "avg_lbp": "Avg LBP",
                    "avg_glcm": "Avg GLCM",
                    "peringkat_1": "Rank #1 Feature",
                }
            )
            .style.format({"Avg LBP": "{:.4f}", "Avg GLCM": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )


# ==============================================================================
# TAB 4: RESEARCH & CITATION
# ==============================================================================
with tab_research:
    section_heading("Publications and Resources")
    pub1, pub2 = st.columns(2, gap="large")
    with pub1:
        render_html(
            f"""
            <div class="slide-card-wrap">
              <div class="slide-card-tab orange">Journal Manuscript (2026)</div>
              <div class="slide-card-body">
                <p><strong>Illumination-Aware Wall ROI-Based Texture Classification for Image-Based House Habitability Assessment</strong></p>
                <p>Yullase Pratiwi, Wahyono, and Kang Hyun Jo. Evaluates eight illumination enhancement scenarios on wall ROI texture representations for front-view house habitability classification.</p>
                <p><a class="pill-link soon-pill" href="{LINKS['article']}">Journal Link (Forthcoming)</a></p>
              </div>
            </div>
            """
        )
    with pub2:
        render_html(
            f"""
            <div class="slide-card-wrap">
              <div class="slide-card-tab">M.Cs. Thesis, Universitas Gadjah Mada (2026)</div>
              <div class="slide-card-body">
                <p><strong>A Classification Model for Assessing House Habitability Based on Wall Conditions Using Texture Analysis Under Varying Lighting Conditions</strong></p>
                <p>Yullase Pratiwi, Department of Computer Science and Electronics, Universitas Gadjah Mada. Supervised by Wahyono, Ph.D.</p>
                <p>
                  <a class="pill-link soon-pill" href="{LINKS['thesis_ugm']}">UGM ETD Repository (Forthcoming)</a>
                  <a class="pill-link navy-outline" href="{LINKS['github']}" target="_blank" rel="noopener noreferrer">GitHub Repo</a>
                </p>
              </div>
            </div>
            """
        )

    section_heading("Authors and Affiliation")
    authors_df = pd.DataFrame(
        [
            {
                "Name": "Yullase Pratiwi",
                "Role": "Lead Researcher (M.Cs. Candidate)",
                "Affiliation": "Dept. of Computer Science & Electronics, Universitas Gadjah Mada",
            },
            {
                "Name": "Wahyono, Ph.D.",
                "Role": "Thesis Supervisor & Corresponding Author",
                "Affiliation": "Dept. of Computer Science & Electronics, Universitas Gadjah Mada",
            },
            {
                "Name": "Kang Hyun Jo",
                "Role": "Journal Co-Author",
                "Affiliation": "Dept. of Electrical Engineering, University of Ulsan",
            },
        ]
    )
    st.dataframe(authors_df, width="stretch", hide_index=True)

    section_heading("BibTeX Citations")
    b1, b2 = st.columns(2, gap="large")
    with b1:
        st.caption("UGM M.Cs. Thesis (2026)")
        st.code(
            f"""@mastersthesis{{pratiwi2026model,
  title  = {{A Classification Model for Assessing House Habitability Based on Wall Conditions Using Texture Analysis Under Varying Lighting Conditions}},
  author = {{Pratiwi, Yullase}},
  school = {{Department of Computer Science and Electronics, Universitas Gadjah Mada}},
  year   = {{2026}},
  url    = {{{LINKS['thesis_ugm']}}}
}}""",
            language="bibtex",
            wrap_lines=True,
        )
    with b2:
        st.caption("Journal Manuscript (2026)")
        st.code(
            f"""@article{{pratiwi2026illumination,
  title   = {{Illumination-Aware Wall ROI-Based Texture Classification for Image-Based House Habitability Assessment}},
  author  = {{Pratiwi, Yullase and Wahyono and Jo, Kang Hyun}},
  journal = {{Manuscript in Preparation}},
  year    = {{2026}},
  url     = {{{LINKS['article']}}}
}}""",
            language="bibtex",
            wrap_lines=True,
        )

    section_heading("Data Privacy, Inference, and Scope")
    render_html(
        """
        <div class="slide-card-wrap">
          <div class="slide-card-tab">Reproducibility and Limitations</div>
          <div class="slide-card-body">
            <p><strong>Field Dataset Privacy:</strong> The full corpus consists of 1,069 front-view residential photos from Pekanbaru, Indonesia. Raw citizen housing photos are excluded from the public repository; aggregated features, verified evaluation tables, code, and trained weights are provided for full reproducibility.</p>
            <p><strong>Exact Exported Weights:</strong> All 24 models under <code>models/</code> (8 Stage 1 ROI, 8 Stage 2 ROI, and 8 Stage 2 Full-Image) were exported directly from the original Google Colab GPU (<code>cuML</code>) runs into portable CPU <code>.npz</code> weights with <strong>214/214 (100%)</strong> prediction agreement against the reported thesis metrics.</p>
            <p><strong>Generalization Scope:</strong> Models were trained on front-view houses in Pekanbaru focusing on exterior wall surfaces. Extreme camera angles, distant shots, or heavily occluded walls outside the training distribution may reduce wall ROI detection quality.</p>
          </div>
        </div>
        """
    )

# ==============================================================================
# FOOTER
# ==============================================================================
render_footer()
