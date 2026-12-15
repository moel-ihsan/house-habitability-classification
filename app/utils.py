"""Data utilities, model caching, editorial design system, and UI helpers for the Streamlit app.

All evaluation metrics are loaded directly from verified pipeline tables in outputs/tables/,
and live inference runs exact trained Stage 1 and Stage 2 weights from models/ via src/inference.py.
"""

from __future__ import annotations

import base64
import html
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "app" / "assets"
BRAND_DIR = ASSETS_DIR / "brand"
BRAND_FAVICON_PATH = BRAND_DIR / "png" / "favicon-64.png"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    FEATURES_FULL_IMAGE_DIR,
    FEATURES_ROI_DIR,
    SCENARIO_DISPLAY_NAMES,
    SCENARIOS,
    TABLES_DIR,
    load_enhancement_config,
)
from src.inference import load_npz_model  # noqa: E402

# Publication and repository links (placeholders use "#" prior to publication)
LINKS = {
    "article": "#",
    "thesis_ugm": "#",
    "github": "https://github.com/yullasepratiwi/house-habitability-classification",
}

LIGHTING_EN = {"Gelap": "Dark", "Normal": "Normal", "Terang": "Bright", "Keseluruhan": "Overall"}

# Six representative samples from the 214 held-out test images
TEST_PRESETS: List[Dict[str, Any]] = [
    {
        "key": "gelap_layak",
        "label": "Dark, Habitable (CLAHE)",
        "image_id": 1625194023,
        "desc": (
            "Low-light test image (L* 46.80) labeled Habitable. "
            "Baseline misclassifies it as Non-Habitable, while CLAHE corrects the prediction with a wide margin."
        ),
    },
    {
        "key": "gelap_tidak_layak",
        "label": "Dark, Non-Habitable (CLAHE)",
        "image_id": 1623579654,
        "desc": (
            "Low-light test image (L* 42.73) labeled Non-Habitable. "
            "Baseline predicts Habitable in error, while CLAHE classifies it accurately."
        ),
    },
    {
        "key": "normal_layak",
        "label": "Normal, Habitable",
        "image_id": 1624068080,
        "desc": (
            "Normal-lighting test image (L* 52.18) with 103 detected wall superpixels "
            "and consistent wall surface texture."
        ),
    },
    {
        "key": "normal_tidak_layak",
        "label": "Normal, Non-Habitable",
        "image_id": 1623725366,
        "desc": (
            "Normal-lighting test image (L* 52.62) labeled Non-Habitable, "
            "corrected by CLAHE after a Baseline misclassification."
        ),
    },
    {
        "key": "terang_layak",
        "label": "Bright, Habitable",
        "image_id": 1624964431,
        "desc": (
            "Bright-lighting test image (L* 53.69) with 88 detected wall superpixels "
            "and high prediction confidence."
        ),
    },
    {
        "key": "ambigu_low_margin",
        "label": "Boundary Case",
        "image_id": 1623754810,
        "desc": (
            "Decision-boundary case under normal lighting (L* 53.15) with nearly equal "
            "class probabilities and high predictive entropy."
        ),
    },
]

# Warm editorial color palette (cream paper, steel blue, warm orange, deep navy, butter yellow)
PALETTE = {
    "paper": "#FDFBF4",
    "surface": "#FFFFFF",
    "butter": "#FAF2C8",
    "blue_wash": "#E6EEF7",
    "blue_card": "#DCE6F3",
    "border": "#CFDCEB",
    "border_strong": "#97AFCB",
    "navy": "#18204B",
    "ink_secondary": "#3D4663",
    "ink_muted": "#5C6682",
    "orange": "#EE6E2E",
    "orange_dark": "#C85518",
    "orange_soft": "#FDF0E8",
    "steel": "#4A6FA5",
    "steel_dark": "#385889",
    "fit": "#157A6E",
    "fit_soft": "#E9F6F4",
}

APP_CSS = """
:root {
  color-scheme: light;
  --paper: #FDFBF4;
  --surface: #FFFFFF;
  --butter: #FAF2C8;
  --blue-wash: #E6EEF7;
  --blue-card: #DCE6F3;
  --border: #CFDCEB;
  --border-strong: #97AFCB;
  --navy: #18204B;
  --ink-secondary: #3D4663;
  --ink-muted: #5C6682;
  --orange: #EE6E2E;
  --orange-dark: #C85518;
  --orange-soft: #FDF0E8;
  --steel: #4A6FA5;
  --steel-dark: #385889;
  --fit: #157A6E;
  --fit-soft: #E9F6F4;
  --font-display: 'Bricolage Grotesque', sans-serif;
  --font-body: 'DM Sans', sans-serif;
  --font: 'DM Sans', sans-serif;
  accent-color: #C85518;
}

html {
  scroll-behavior: smooth;
}

html, body, [data-testid="stAppViewContainer"], .stApp,
.stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea,
[data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] p,
[data-testid="stMetricLabel"] p,
[data-testid="stCaptionContainer"] p,
[data-baseweb="select"],
[data-baseweb="select"] span,
[data-baseweb="input"] input {
  font-family: var(--font-body) !important;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
  background-color: var(--paper) !important;
  color: var(--navy);
}

code, pre, [data-testid="stCode"] code, [data-testid="stCode"] pre {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
}

/* Hide default Streamlit header chrome so Hero never clips */
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
#MainMenu,
footer {
  display: none !important;
}

.block-container {
  max-width: 1220px;
  padding-top: 24px !important;
  padding-bottom: 40px !important;
}

a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible {
  outline: 2px solid var(--navy) !important;
  outline-offset: 2px !important;
}

/* Hero Bento container */
.hero-canvas {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 20px 28px 28px 28px;
  margin-bottom: 24px;
  position: relative;
  overflow: hidden;
}

.hero-nav {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
  padding-bottom: 18px;
  margin-bottom: 24px;
  border-bottom: 1px solid #E7EEF6;
}
.brand-mark {
  font-family: var(--font-display) !important;
  font-size: 21px;
  font-weight: 700;
  color: var(--navy);
  letter-spacing: -0.025em;
  display: inline-flex;
  align-items: center;
  gap: 9px;
}
.brand-mark-text {
  font-family: var(--font-display) !important;
  display: inline-flex;
  align-items: baseline;
  line-height: 1;
}
.brand-mark-text .accent {
  font-family: var(--font-display) !important;
  color: var(--orange-dark);
}
.nav-meta-list {
  display: flex;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
  font-size: 13px;
  font-weight: 500;
  color: var(--ink-muted);
}
.nav-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.pill-link {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 7px 15px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  text-decoration: none !important;
  border: 1px solid var(--border-strong);
  color: var(--navy) !important;
  background: var(--surface);
  transition: background-color 150ms ease, border-color 150ms ease, color 150ms ease;
}
.pill-link:hover {
  background: var(--blue-wash);
  border-color: var(--steel);
  color: var(--steel-dark) !important;
}
.pill-link.soon-pill {
  background: var(--paper);
  border-color: var(--border);
  color: var(--ink-muted) !important;
}
.pill-link.navy-outline {
  border-color: var(--navy);
  color: var(--navy) !important;
}
.pill-link.navy-outline:hover {
  background: var(--navy);
  color: #FFFFFF !important;
}

.hero-split {
  display: grid;
  grid-template-columns: 0.96fr 1.14fr;
  gap: 28px;
  align-items: center;
}
@media (max-width: 920px) {
  .hero-split { grid-template-columns: 1fr; }
}

.hero-h1 {
  font-family: var(--font-display) !important;
  font-size: 42px !important;
  line-height: 1.08 !important;
  font-weight: 800 !important;
  color: var(--navy) !important;
  margin: 0 0 12px 0 !important;
  padding: 0 !important;
  letter-spacing: -0.025em;
}
.hero-h1 .sub-line {
  font-family: var(--font-display) !important;
  font-weight: 500 !important;
  display: block;
  margin-top: 2px;
}
.hero-desc {
  font-family: var(--font-body) !important;
  font-size: 15px !important;
  line-height: 1.58 !important;
  color: var(--ink-secondary) !important;
  margin: 0 0 20px 0 !important;
  padding: 0 !important;
  max-width: 470px;
}

.hero-cta-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 28px;
}
.cta-orange {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 11px 22px;
  border-radius: 10px;
  background: var(--orange-dark);
  color: #FFFFFF !important;
  font-size: 14px;
  font-weight: 600;
  text-decoration: none !important;
  transition: background-color 150ms ease;
}
.cta-orange:hover {
  background: #A94511;
  color: #FFFFFF !important;
}
.cta-arrow-box {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 42px;
  height: 42px;
  border-radius: 10px;
  background: var(--navy);
  color: var(--orange) !important;
  font-size: 18px;
  font-weight: 700;
  text-decoration: none !important;
  transition: background-color 150ms ease;
}
.cta-arrow-box:hover {
  background: var(--steel-dark);
  color: #FFFFFF !important;
}
.cta-text-link {
  font-size: 14px;
  font-weight: 600;
  color: var(--ink-secondary) !important;
  text-decoration: none !important;
  padding: 6px 8px;
}
.cta-text-link:hover {
  color: var(--navy) !important;
  text-decoration: underline !important;
}

.hero-stack-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--ink-muted);
  margin-bottom: 10px;
}
.hero-stack-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  max-width: 430px;
}
.stack-pill {
  background: var(--paper);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 7px 10px;
  font-size: 12px;
  font-weight: 600;
  color: var(--ink-secondary);
  text-align: center;
}

/* Bento Collage right column */
.bento-right {
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.bento-top-row {
  display: grid;
  grid-template-columns: 0.88fr 1.12fr;
  gap: 12px;
  align-items: stretch;
}
@media (max-width: 600px) {
  .bento-top-row { grid-template-columns: 1fr; }
}
.bento-left-stack {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.bento-orange-main {
  background: var(--orange);
  border-radius: 16px;
  padding: 18px 18px 16px 18px;
  color: #FFFFFF;
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.bento-orange-kicker {
  display: inline-block;
  align-self: flex-start;
  background: rgba(24, 32, 75, 0.22);
  color: #FFFFFF;
  font-size: 11px;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 999px;
}
.bento-orange-num {
  font-family: var(--font-display) !important;
  font-size: 36px;
  font-weight: 800;
  line-height: 1.08;
  margin: 10px 0 6px 0;
  font-variant-numeric: tabular-nums;
}
.bento-orange-desc {
  font-size: 12.5px;
  line-height: 1.45;
  color: #FFF7F2;
  margin: 0;
}
.bento-orange-sub {
  background: var(--butter);
  border: 1px solid #E5D79D;
  border-radius: 14px;
  padding: 12px 16px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.bento-sub-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--ink-secondary);
  line-height: 1.3;
}
.bento-sub-num {
  font-family: var(--font-display) !important;
  font-size: 20px;
  font-weight: 800;
  color: var(--navy);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.bento-visual-wrap {
  position: relative;
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 10px;
  align-items: center;
  background: var(--paper);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 10px 10px 10px 12px;
}
.bento-visual-img {
  width: 100%;
  height: 224px;
  object-fit: contain;
  border-radius: 12px;
  display: block;
}
.bento-stat-col {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.navy-stat-chip {
  background: var(--navy);
  color: #FFFFFF;
  border-radius: 12px;
  padding: 9px 13px;
  min-width: 112px;
}
.navy-stat-k {
  font-size: 10.5px;
  color: #C7D4E8;
  line-height: 1.2;
  white-space: nowrap;
}
.navy-stat-v {
  font-family: var(--font-display) !important;
  font-size: 19px;
  font-weight: 800;
  color: #FF8B47;
  line-height: 1.15;
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
}

.bento-bottom-card {
  background: var(--paper);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 10px 14px;
  display: grid;
  grid-template-columns: 1.45fr 0.75fr;
  gap: 12px;
  align-items: center;
}
@media (max-width: 600px) {
  .bento-bottom-card { grid-template-columns: 1fr; }
}
.bento-bottom-img {
  width: 100%;
  height: 122px;
  object-fit: contain;
  border-radius: 10px;
  display: block;
}
.bento-bottom-note {
  background: var(--blue-wash);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 10px 12px;
}
.bento-bottom-title {
  font-family: var(--font-display) !important;
  font-size: 13px;
  font-weight: 700;
  color: var(--navy);
  margin-bottom: 4px;
}
.bento-bottom-text {
  font-size: 12px;
  line-height: 1.45;
  color: var(--ink-secondary);
}

/* Section heading and editorial cards */
.sec-head {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 24px 0 12px 0;
}
.sec-head-plus {
  color: var(--orange);
  font-family: var(--font-display) !important;
  font-size: 20px;
  font-weight: 800;
  line-height: 1;
}
.sec-head-text {
  font-family: var(--font-display) !important;
  font-size: 20px !important;
  font-weight: 700 !important;
  line-height: 1.25 !important;
  color: var(--navy) !important;
  margin: 0 !important;
  padding: 0 !important;
}
.sec-head-line {
  flex: 1;
  height: 1px;
  background: var(--border);
}

.slide-card-wrap {
  margin-bottom: 14px;
}
.slide-card-tab {
  display: inline-block;
  background: var(--steel);
  color: #FFFFFF;
  font-family: var(--font-display) !important;
  font-size: 13px;
  font-weight: 700;
  padding: 7px 16px;
  border-radius: 10px 10px 0 0;
}
.slide-card-tab.orange {
  background: var(--orange-dark);
}
.slide-card-body {
  background: var(--blue-card);
  border: 1px solid var(--border);
  border-radius: 0 14px 14px 14px;
  padding: 16px 18px;
  font-size: 14px;
  line-height: 1.6;
  color: var(--navy);
}
.slide-card-body p {
  margin: 0 0 10px 0;
}
.slide-card-body p:last-child {
  margin-bottom: 0;
}

.orange-banner {
  background: var(--orange-dark);
  color: #FFFFFF;
  border-radius: 14px;
  padding: 14px 18px;
  font-size: 14px;
  line-height: 1.55;
  margin: 10px 0 16px 0;
}
.orange-banner strong {
  color: #FFFFFF;
}

.butter-note {
  background: var(--butter);
  border: 1px solid #E5D69B;
  border-radius: 12px;
  padding: 12px 16px;
  font-size: 14px;
  line-height: 1.55;
  color: var(--navy);
  margin: 8px 0 14px 0;
}

.model-summary-chip {
  background: var(--blue-wash);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 14px;
  font-size: 13px;
  color: var(--navy);
  line-height: 1.45;
  font-variant-numeric: tabular-nums;
  margin-top: 24px;
}
.model-summary-chip strong {
  color: var(--steel-dark);
  font-weight: 700;
}

/* Stage 2 prediction card */
.result-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 5px solid var(--fit);
  border-radius: 14px;
  padding: 20px 24px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 16px;
  margin: 12px 0 16px 0;
}
.result-card.unfit {
  border-left-color: var(--orange-dark);
}
.result-kicker {
  font-size: 12px;
  font-weight: 600;
  color: var(--ink-muted);
  margin-bottom: 4px;
}
.result-verdict {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-family: var(--font-display) !important;
  font-size: 26px;
  font-weight: 800;
  color: var(--fit);
  line-height: 1.2;
}
.result-card.unfit .result-verdict {
  color: var(--orange-dark);
}
.verdict-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 30px;
  height: 30px;
  border-radius: 8px;
  font-size: 16px;
  font-weight: 700;
  background: var(--fit-soft);
  color: var(--fit);
  border: 1px solid #B6DFD9;
}
.result-card.unfit .verdict-mark {
  background: var(--orange-soft);
  color: var(--orange-dark);
  border-color: #F2C4A8;
}
.result-meta {
  margin-top: 6px;
  font-size: 13px;
  color: var(--ink-secondary);
}
.result-stats {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
}
.rstat-box {
  background: var(--paper);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 14px;
  min-width: 104px;
  text-align: center;
}
.rstat-box.primary {
  background: var(--fit-soft);
  border-color: #9FD6CE;
}
.result-card.unfit .rstat-box.primary {
  background: var(--orange-soft);
  border-color: #EAB89B;
}
.rstat-k {
  font-size: 11px;
  font-weight: 600;
  color: var(--ink-muted);
}
.rstat-v {
  font-family: var(--font-display) !important;
  margin-top: 2px;
  font-size: 19px;
  font-weight: 700;
  color: var(--navy);
  font-variant-numeric: tabular-nums;
}

/* Probability bars */
.prob-shell {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 16px 20px;
  margin-bottom: 16px;
}
.prob-line {
  display: grid;
  grid-template-columns: 148px 1fr 68px;
  align-items: center;
  gap: 12px;
  margin: 8px 0;
}
.prob-label {
  font-size: 14px;
  font-weight: 600;
  color: var(--navy);
}
.prob-track {
  height: 12px;
  background: #ECEFF5;
  border-radius: 6px;
  overflow: hidden;
  border: 1px solid var(--border);
}
.prob-bar {
  height: 100%;
  border-radius: 5px;
}
.prob-val {
  font-size: 14px;
  font-weight: 700;
  text-align: right;
  color: var(--navy);
  font-variant-numeric: tabular-nums;
}

/* Single-row tabs with aria-selected border indicator */
.stTabs [role="tablist"],
.stTabs [data-baseweb="tab-list"] {
  display: flex;
  flex-wrap: nowrap;
  overflow-x: auto;
  gap: 8px;
  border-bottom: 2px solid var(--border);
}
.stTabs [role="tab"],
.stTabs [data-baseweb="tab"] {
  flex: none;
  font-family: var(--font-display) !important;
  font-size: 15px !important;
  font-weight: 600 !important;
  color: var(--ink-muted);
  padding: 10px 18px;
  background: transparent;
  border-radius: 10px 10px 0 0;
}
.stTabs [role="tab"] p,
.stTabs [data-baseweb="tab"] p {
  font-family: var(--font-display) !important;
  font-size: 15px !important;
  font-weight: 600 !important;
}
.stTabs [role="tab"][aria-selected="true"],
.stTabs [data-baseweb="tab"][aria-selected="true"] {
  color: var(--navy) !important;
  border-bottom: 3px solid var(--orange-dark) !important;
  background: var(--surface);
}
.stTabs [data-baseweb="tab-highlight"] {
  background-color: var(--orange-dark) !important;
}

.stButton > button, .stDownloadButton > button {
  border-radius: 10px !important;
  font-family: var(--font-body) !important;
  font-weight: 600 !important;
  font-size: 13px !important;
}

[data-testid="stMetric"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
}
[data-testid="stMetricValue"] {
  font-family: var(--font-display) !important;
  font-variant-numeric: tabular-nums;
  color: var(--navy);
}

/* Editorial footer */
.site-footer {
  margin-top: 44px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 24px 28px;
  position: relative;
  overflow: hidden;
}
.footer-corner {
  position: absolute;
  bottom: 0;
  right: 0;
  width: 36px;
  height: 36px;
  pointer-events: none;
}
.footer-sq1 {
  position: absolute;
  bottom: 0;
  right: 0;
  width: 18px;
  height: 18px;
  background: var(--steel);
}
.footer-sq2 {
  position: absolute;
  bottom: 18px;
  right: 18px;
  width: 18px;
  height: 18px;
  background: var(--blue-card);
}
.footer-grid {
  display: grid;
  grid-template-columns: 1.4fr 1fr;
  gap: 24px;
  align-items: center;
}
@media (max-width: 780px) {
  .footer-grid { grid-template-columns: 1fr; }
}
.footer-brand {
  font-family: var(--font-display) !important;
  font-size: 18px;
  font-weight: 700;
  color: var(--navy);
  margin-bottom: 8px;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  letter-spacing: -0.02em;
}
.footer-brand .accent {
  font-family: var(--font-display) !important;
  color: var(--orange-dark);
}
.footer-text {
  font-size: 13px;
  line-height: 1.6;
  color: var(--ink-secondary);
  margin: 0;
}
.footer-links {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  justify-content: flex-end;
  padding-right: 24px;
}
@media (max-width: 780px) {
  .footer-links { justify-content: flex-start; padding-right: 0; }
}

@media (forced-colors: active) {
  .hero-canvas, .result-card, .prob-shell, .slide-card-body, .site-footer, .rstat-box {
    border: 1px solid CanvasText !important;
  }
  .stTabs [role="tab"][aria-selected="true"],
  .stTabs [data-baseweb="tab"][aria-selected="true"] {
    border-bottom: 3px solid Highlight !important;
  }
  .prob-bar {
    background: Highlight !important;
  }
}
"""


def render_html(markup: str) -> None:
    """Safely render HTML in Streamlit without triggering indented Markdown code blocks."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_theme_css() -> None:
    render_html(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
        <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;600;700;800&family=DM+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
        """
    )
    render_html(f"<style>{APP_CSS}</style>")


@st.cache_data
def load_brand_mark_svg(size: int = 24) -> str:
    """Load the palette-adapted inline SVG mark with accessible decorative attributes."""
    path = BRAND_DIR / "svg" / "02-mark-for-light-bg.svg"
    if not path.exists():
        raise FileNotFoundError(f"Brand mark SVG not found: {path}")
    svg = path.read_text(encoding="utf-8").strip()
    svg = svg.replace('width="512" height="512"', f'width="{size}" height="{size}" aria-hidden="true" focusable="false"')
    return svg


@st.cache_data
def load_asset_data_uri(filename: str) -> str:
    """Load a lightweight WebP asset from app/assets/ as a base64 data URI."""
    path = ASSETS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Asset not found: {path}")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/webp;base64,{b64}"


def section_heading(title: str) -> None:
    render_html(
        f"""
        <div class="sec-head">
          <span class="sec-head-plus" aria-hidden="true">+</span>
          <div class="sec-head-text" role="heading" aria-level="2">{html.escape(title)}</div>
          <span class="sec-head-line" aria-hidden="true"></span>
        </div>
        """
    )


def render_prediction_card(
    pred: Dict[str, Any],
    model_caption: str,
    ground_truth_text: str | None = None,
) -> None:
    is_fit = pred["pred_int"] == 1
    card_cls = "result-card" if is_fit else "result-card unfit"
    mark = "✓" if is_fit else "×"
    gt_html = (
        f", ground truth: <strong>{html.escape(ground_truth_text)}</strong>"
        if ground_truth_text
        else ""
    )
    render_html(
        f"""
        <div class="{card_cls}" role="region" aria-label="Stage 2 habitability prediction">
          <div>
            <div class="result-kicker">Stage 2 classification result</div>
            <div class="result-verdict">
              <span class="verdict-mark" aria-hidden="true">{mark}</span>
              <span>{html.escape(pred['pred_label'])}</span>
            </div>
            <div class="result-meta">{html.escape(model_caption)}{gt_html}</div>
          </div>
          <div class="result-stats">
            <div class="rstat-box">
              <div class="rstat-k">Entropy (H)</div>
              <div class="rstat-v">{pred['entropy']:.3f}</div>
            </div>
            <div class="rstat-box">
              <div class="rstat-k">Margin</div>
              <div class="rstat-v">{pred['margin'] * 100:.1f}%</div>
            </div>
            <div class="rstat-box primary">
              <div class="rstat-k">Confidence</div>
              <div class="rstat-v">{pred['confidence'] * 100:.1f}%</div>
            </div>
          </div>
        </div>
        """
    )


def render_prob_bars(prob_layak: float, prob_tidak_layak: float) -> None:
    rows = [
        ("Habitable", prob_layak * 100.0, PALETTE["fit"]),
        ("Non-Habitable", prob_tidak_layak * 100.0, PALETTE["orange_dark"]),
    ]
    rows.sort(key=lambda r: r[1], reverse=True)
    items = "".join(
        f'<div class="prob-line">'
        f'<div class="prob-label">{name}</div>'
        f'<div class="prob-track"><div class="prob-bar" style="width:{pct:.2f}%;background:{color};"></div></div>'
        f'<div class="prob-val">{pct:.2f}%</div>'
        f"</div>"
        for name, pct, color in rows
    )
    render_html(f'<div class="prob-shell">{items}</div>')


def render_footer() -> None:
    mark_svg = load_brand_mark_svg(size=18)
    render_html(
        f"""
        <div class="site-footer" role="contentinfo">
          <div class="footer-corner" aria-hidden="true">
            <div class="footer-sq1"></div>
            <div class="footer-sq2"></div>
          </div>
          <div class="footer-grid">
            <div>
              <div class="footer-brand">{mark_svg}<span class="brand-mark-text">habita<span class="accent">wall</span></span></div>
              <p class="footer-text">
                Master of Computer Science Research, Department of Computer Science and Electronics,
                Universitas Gadjah Mada (2026). Author: Yullase Pratiwi. Supervisor: Wahyono, Ph.D.
              </p>
            </div>
            <div class="footer-links">
              <a class="pill-link navy-outline" href="{LINKS['github']}" target="_blank" rel="noopener noreferrer">GitHub Repo</a>
              <a class="pill-link soon-pill" href="{LINKS['article']}">Journal Article</a>
              <a class="pill-link soon-pill" href="{LINKS['thesis_ugm']}">UGM Thesis</a>
            </div>
          </div>
        </div>
        """
    )


def apply_editorial_plotly_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["paper"],
        font=dict(
            color=PALETTE["navy"],
            family="DM Sans, -apple-system, BlinkMacSystemFont, sans-serif",
            size=12,
        ),
        height=height,
        margin=dict(l=48, r=20, t=42, b=56),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(size=12, color=PALETTE["ink_secondary"]),
        ),
        xaxis=dict(gridcolor="#E5EBF3", linecolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
        yaxis=dict(gridcolor="#E5EBF3", linecolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
    )
    return fig


@st.cache_data
def load_sample_image_rgb(image_id: int) -> Any:
    """Load a 250x250 sample test image from app/assets/samples/."""
    import numpy as np
    from PIL import Image

    path = ASSETS_DIR / "samples" / f"{int(image_id)}.jpg"
    if not path.exists():
        return None
    return np.array(Image.open(path).convert("RGB"))


@st.cache_data(max_entries=48)
def run_cached_sample_visuals(image_id: int, scenario_key: str, pipeline_mode: str) -> Dict[str, Any] | None:
    """Run and cache visual pipeline stages (Enhancement, SLIC, Stage 1 ROI) for a sample image."""
    from src.inference import classify_uploaded_image

    img_rgb = load_sample_image_rgb(image_id)
    if img_rgb is None:
        return None
    meta = load_enhancement_meta_cached()
    s1_model = get_stage1_model(scenario_key) if pipeline_mode == "roi" else None
    s2_model = get_stage2_model(scenario_key, pipeline_mode)
    return classify_uploaded_image(
        image_rgb=img_rgb,
        scenario_key=scenario_key,
        pipeline_mode=pipeline_mode,
        stage1_model=s1_model,
        stage2_model=s2_model,
        meta=meta,
    )


@st.cache_data
def load_table(filename: str) -> pd.DataFrame:
    path = TABLES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Output table not found: {path}")
    return pd.read_csv(path)


@st.cache_data
def load_test_features(scenario_key: str, pipeline_mode: str = "roi") -> pd.DataFrame:
    if pipeline_mode == "full_image":
        path = FEATURES_FULL_IMAGE_DIR / f"{scenario_key}_test_image_level_features_full_image.csv"
    else:
        path = FEATURES_ROI_DIR / f"test_image_level_features_{scenario_key}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Test feature file not found: {path}")
    return pd.read_csv(path)


@st.cache_data
def load_enhancement_meta_cached() -> Dict[str, Any]:
    return load_enhancement_config()


@st.cache_resource(max_entries=2)
def get_stage1_model(scenario_key: str) -> Dict[str, Any]:
    return load_npz_model("stage1", scenario_key)


@st.cache_resource(max_entries=16)
def get_stage2_model(scenario_key: str, pipeline_mode: str = "roi") -> Dict[str, Any]:
    kind = "stage2_full" if pipeline_mode == "full_image" else "stage2_roi"
    return load_npz_model(kind, scenario_key)


@st.cache_data
def get_key_summary_numbers() -> Dict[str, Any]:
    """Load headline evaluation metrics directly from outputs/tables/."""
    df_split = load_table("01_dataset_split.csv")
    df_s1 = load_table("06_stage1_test_results.csv")
    df_s2 = load_table("07_stage2_test_results.csv")
    df_abl = load_table("10_ablation_roi_vs_full_image.csv")
    df_light = load_table("12_lighting_subgroup_f1_all_scenarios.csv")
    df_pred = load_table("13_stage2_test_predictions_all_scenarios.csv")
    df_fi1 = load_table("08_feature_importance_stage1_summary.csv")
    df_fi2 = load_table("09_feature_importance_stage2_summary.csv")

    total_row = df_split[df_split["kelompok_data"].str.contains("Total", case=False)].iloc[0]
    test_row = df_split[df_split["kelompok_data"].str.contains("Test", case=False)].iloc[0]

    s2_base = df_s2[df_s2["scenario_id"] == "baseline_nested"].iloc[0]
    s2_clahe = df_s2[df_s2["scenario_id"] == "clahe_nested"].iloc[0]
    s2_ret = df_s2[df_s2["scenario_id"] == "retinex_nested"].iloc[0]

    s1_base = df_s1[df_s1["scenario_id"] == "baseline_nested"].iloc[0]
    s1_clahe = df_s1[df_s1["scenario_id"] == "clahe_nested"].iloc[0]
    s1_best = df_s1.sort_values("f1_macro", ascending=False).iloc[0]

    abl_clahe = df_abl[df_abl["scenario_id"] == "clahe_nested"].iloc[0]
    light_gelap = df_light[df_light["kelompok"] == "Gelap"].iloc[0]
    light_normal = df_light[df_light["kelompok"] == "Normal"].iloc[0]
    light_terang = df_light[df_light["kelompok"] == "Terang"].iloc[0]

    y_true = df_pred["true_int"]
    p_base = df_pred["pred_baseline_nested"]
    p_clahe = df_pred["pred_clahe_nested"]
    improved = int(((p_base != y_true) & (p_clahe == y_true)).sum())
    worsened = int(((p_base == y_true) & (p_clahe != y_true)).sum())

    return {
        "total_images": int(total_row["jumlah_citra"]),
        "total_tidak_layak": int(total_row["tidak_layak"]),
        "total_layak": int(total_row["layak"]),
        "test_images": int(test_row["jumlah_citra"]),
        "stage1_baseline_f1": float(s1_base["f1_macro"]),
        "stage1_clahe_f1": float(s1_clahe["f1_macro"]),
        "stage1_best_scenario": str(s1_best["skenario"]),
        "stage1_best_f1": float(s1_best["f1_macro"]),
        "stage2_baseline_f1": float(s2_base["f1_macro"]),
        "stage2_clahe_f1": float(s2_clahe["f1_macro"]),
        "stage2_clahe_acc": float(s2_clahe["accuracy"]),
        "stage2_clahe_delta": float(s2_clahe["delta_f1_macro"]),
        "stage2_clahe_pct": float(s2_clahe["pct_change_vs_baseline"]),
        "stage2_clahe_correct": int(s2_clahe["n_correct"]),
        "stage2_baseline_correct": int(s2_base["n_correct"]),
        "stage2_retinex_f1": float(s2_ret["f1_macro"]),
        "ablation_full_clahe_f1": float(abl_clahe["f1_macro_citra_penuh"]),
        "light_gelap_base": float(light_gelap["Baseline"]),
        "light_gelap_clahe": float(light_gelap["CLAHE"]),
        "light_normal_base": float(light_normal["Baseline"]),
        "light_normal_clahe": float(light_normal["CLAHE"]),
        "light_terang_base": float(light_terang["Baseline"]),
        "light_terang_clahe": float(light_terang["CLAHE"]),
        "transition_improved": improved,
        "transition_worsened": worsened,
        "transition_net": improved - worsened,
        "fi_s1_avg_glcm": float(df_fi1["avg_glcm"].mean()),
        "fi_s1_avg_lbp": float(df_fi1["avg_lbp"].mean()),
        "fi_s2_avg_lbp": float(df_fi2["avg_lbp"].mean()),
        "fi_s2_avg_glcm": float(df_fi2["avg_glcm"].mean()),
        "fi_s2_lbp_top10_total": int(df_fi2["lbp_top10"].sum()),
    }


def scenario_label(scenario_key: str) -> str:
    return SCENARIO_DISPLAY_NAMES.get(scenario_key, scenario_key)


def all_scenario_keys() -> List[str]:
    return list(SCENARIOS)
