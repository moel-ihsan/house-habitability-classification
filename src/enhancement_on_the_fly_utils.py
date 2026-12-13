
import json
from pathlib import Path
import cv2
import numpy as np


def load_enhancement_meta(meta_path):
    meta_path = Path(meta_path)
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata enhancement tidak ditemukan: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_scenario_name(scenario_name, meta=None):
    scenario_name = str(scenario_name)
    if scenario_name in ["baseline", "baseline_nested"]:
        return "baseline_nested"
    aliases = {}
    if meta is not None:
        aliases = meta.get("legacy_scenario_aliases", {})
    return aliases.get(scenario_name, scenario_name)


def white_balance_gray_world(img_bgr):
    img = img_bgr.astype(np.float32)
    b, g, r = cv2.split(img)
    mean_b, mean_g, mean_r = np.mean(b), np.mean(g), np.mean(r)
    mean_gray = (mean_b + mean_g + mean_r) / 3.0
    b = np.clip(b * (mean_gray / (mean_b + 1e-8)), 0, 255)
    g = np.clip(g * (mean_gray / (mean_g + 1e-8)), 0, 255)
    r = np.clip(r * (mean_gray / (mean_r + 1e-8)), 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)


def apply_clahe_bgr(img_bgr, clip_limit, tile_grid_size, sigma_s, sigma_r, r):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit),
                             tileGridSize=tuple(tile_grid_size))
    l_clahe = clahe.apply(l)
    d = 2 * int(r) + 1
    l_bf = cv2.bilateralFilter(l_clahe, d=d,
                                sigmaColor=float(sigma_r),
                                sigmaSpace=float(sigma_s))
    return cv2.cvtColor(cv2.merge([l_bf, a, b]), cv2.COLOR_LAB2BGR)


def multi_scale_retinex(img_bgr, sigma_list):
    img_norm = img_bgr.astype(np.float32) / 255.0
    eps = 1e-6
    msr = np.zeros_like(img_norm, dtype=np.float32)
    w = 1.0 / len(sigma_list)
    for sigma in sigma_list:
        blur = cv2.GaussianBlur(img_norm, (0, 0), float(sigma))
        msr += w * (np.log(img_norm + eps) - np.log(blur + eps))
    return msr


def color_restoration_factor(img_bgr, alpha=125.0, beta=46.0):
    img_float = img_bgr.astype(np.float32) + 1.0
    img_sum = np.sum(img_float, axis=2, keepdims=True)
    return beta * (np.log(alpha * img_float) - np.log(img_sum + 1e-8))


def normalize_msrcr(img_float, low_clip=1, high_clip=99):
    img = np.nan_to_num(img_float, nan=0.0, posinf=255.0,
                        neginf=0.0).astype(np.float32)
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[2]):
        ch = img[:, :, c]
        lo = np.percentile(ch, low_clip)
        hi = np.percentile(ch, high_clip)
        if hi - lo < 1e-8:
            out[:, :, c] = np.clip(ch, 0, 255)
        else:
            ch = np.clip(ch, lo, hi)
            out[:, :, c] = (ch - lo) / (hi - lo) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_msrcr(img_bgr, sigma_list, G, b, low_clip=1, high_clip=99):
    msr = multi_scale_retinex(img_bgr, sigma_list=sigma_list)
    crf = color_restoration_factor(img_bgr)
    raw = float(G) * (msr * crf) + float(b)
    return normalize_msrcr(raw, low_clip=low_clip, high_clip=high_clip)


def apply_enhancement_by_scenario(img_bgr, scenario_name, meta):
    scenario_name = normalize_scenario_name(scenario_name, meta)
    if scenario_name == "baseline_nested":
        return img_bgr.copy()
    scenarios = meta["enhancement_scenarios"]
    if scenario_name not in scenarios:
        raise ValueError(
            f"Skenario {scenario_name} tidak dikenal. "
            f"Pilihan: baseline_nested + {list(scenarios.keys())}"
        )
    steps = scenarios[scenario_name]
    out = img_bgr.copy()
    for step in steps:
        if step == "wb":
            out = white_balance_gray_world(out)
        elif step == "clahe":
            clahe_cfg = meta["selected_clahe"]
            out = apply_clahe_bgr(
                out,
                clip_limit=clahe_cfg["clip_limit"],
                tile_grid_size=tuple(clahe_cfg["tile_grid_size"]),
                sigma_s=clahe_cfg["sigma_s"],
                sigma_r=clahe_cfg["sigma_r"],
                r=clahe_cfg["r"],
            )
        elif step == "retinex":
            ret_cfg = meta["selected_retinex"]
            # Mendukung low_clip/high_clip (revisi) dengan fallback ke default
            low_c  = ret_cfg.get("low_clip",  1)
            high_c = ret_cfg.get("high_clip", 99)
            out = apply_msrcr(
                out,
                sigma_list=tuple(ret_cfg["sigma_list"]),
                G=ret_cfg["G"],
                b=ret_cfg["b"],
                low_clip=low_c,
                high_clip=high_c,
            )
        else:
            raise ValueError(f"Step enhancement tidak dikenal: {step}")
    return out


def read_image_for_experiment(image_path, experiment_name, meta, return_bgr=False):
    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Gagal membaca image: {image_path}")
    img_bgr_used = apply_enhancement_by_scenario(img_bgr, experiment_name, meta)
    if return_bgr:
        return img_bgr_used
    return cv2.cvtColor(img_bgr_used, cv2.COLOR_BGR2RGB)
