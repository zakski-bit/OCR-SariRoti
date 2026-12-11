"""
Priority 4: Progressive Degradation ("Makin Burik") Curriculum Generator & Preprocessor Benchmark.

Takes clean Form 4T photos and/or real self-learning crops and generates 4 progressive
degradation levels (Level 1 Ringan -> Level 2 Sedang -> Level 3 Burik C50H -> Level 4 Ekstrem):
- Downscale/upscale optical blur (simulates low-res C50H sensor)
- Dry dot-matrix ribbon fading & missing 9-pin horizontal scanlines
- Uneven overhead light vignette & shadow gradients
- Horizontal paper fold creases
- Heavy JPEG compression artifacts & sensor grain
- Small handheld rotation/skew

Outputs:
1. `dataset/curriculum_burik/sheets/` — degraded full Form 4T sheets + recovery previews
2. `dataset/curriculum_burik/crops/` — labeled Qty crops (real + realistic 9-pin dot-matrix)
   progressively degraded across Levels 1..4 with `manifest.jsonl` ready for Vision-Backbone CRNN training.
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from image_preprocessor import (
    assess_image_quality,
    auto_deskew_and_straighten,
    enhance_dotmatrix_for_stage1,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LEVEL_PROFILES: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "level1_ringan",
        "downscale": 0.88,
        "blur_sigma": 0.4,
        "fade_alpha": 0.90,
        "fade_beta": 16.0,
        "shadow_strength": 0.14,
        "crease_prob": 0.25,
        "missing_pin_prob": 0.05,
        "jpeg_quality": 76,
        "noise_std": 3.0,
        "max_angle": 1.2,
    },
    2: {
        "name": "level2_sedang",
        "downscale": 0.72,
        "blur_sigma": 0.85,
        "fade_alpha": 0.78,
        "fade_beta": 34.0,
        "shadow_strength": 0.24,
        "crease_prob": 0.55,
        "missing_pin_prob": 0.12,
        "jpeg_quality": 54,
        "noise_std": 6.0,
        "max_angle": 2.4,
    },
    3: {
        "name": "level3_burik_c50h",
        "downscale": 0.56,
        "blur_sigma": 1.25,
        "fade_alpha": 0.66,
        "fade_beta": 52.0,
        "shadow_strength": 0.34,
        "crease_prob": 0.80,
        "missing_pin_prob": 0.20,
        "jpeg_quality": 35,
        "noise_std": 9.5,
        "max_angle": 3.5,
    },
    4: {
        "name": "level4_ekstrem",
        "downscale": 0.44,
        "blur_sigma": 1.65,
        "fade_alpha": 0.55,
        "fade_beta": 68.0,
        "shadow_strength": 0.44,
        "crease_prob": 0.95,
        "missing_pin_prob": 0.28,
        "jpeg_quality": 22,
        "noise_std": 13.0,
        "max_angle": 4.8,
    },
}


def degrade_image(
    img_bgr: np.ndarray,
    level: int = 2,
    rng: Optional[random.Random] = None,
    is_crop: bool = False,
) -> np.ndarray:
    """
    Apply realistic warehouse dot-matrix degradation at difficulty `level` (1..4).
    """
    rng = rng or random.Random()
    prof = LEVEL_PROFILES[max(1, min(4, int(level)))]
    out = img_bgr.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]

    # 1. Slight handheld rotation/skew
    max_ang = prof["max_angle"] * (0.45 if is_crop else 1.0)
    ang = rng.uniform(-max_ang, max_ang)
    if abs(ang) > 0.25:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2. Missing 9-pin horizontal strike line (classic worn dot-matrix head)
    if rng.random() < prof["missing_pin_prob"] and h >= 20:
        n_lines = 1 if is_crop else rng.randint(2, 5)
        for _ in range(n_lines):
            y_pin = rng.randint(int(h * 0.15), int(h * 0.85))
            thick = 1 if is_crop else rng.randint(1, 2)
            bg_val = int(np.percentile(out, 85))
            out[y_pin : min(h, y_pin + thick), :] = np.clip(
                out[y_pin : min(h, y_pin + thick), :].astype(np.float32) * 0.35 + bg_val * 0.65,
                0,
                255,
            ).astype(np.uint8)

    # 3. Dry ribbon fading (lifts dark ink toward paper gray)
    alpha = prof["fade_alpha"] * rng.uniform(0.94, 1.06)
    beta = prof["fade_beta"] * rng.uniform(0.85, 1.15)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 4. Uneven overhead lighting gradient / shadow
    strength = prof["shadow_strength"] * rng.uniform(0.8, 1.2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle_rad = rng.uniform(0, 2 * math.pi)
    grad = (xx / max(w, 1)) * math.cos(angle_rad) + (yy / max(h, 1)) * math.sin(angle_rad)
    grad = (grad - grad.min()) / max(float(grad.max() - grad.min()), 1e-5)
    illum = 1.0 - strength * grad
    out = np.clip(out.astype(np.float32) * illum[:, :, np.newaxis], 0, 255).astype(np.uint8)

    # 5. Horizontal paper fold crease (on full sheets)
    if not is_crop and rng.random() < prof["crease_prob"]:
        cy = rng.randint(int(h * 0.30), int(h * 0.72))
        band = max(6, int(h * 0.015))
        y1, y2 = max(0, cy - band), min(h, cy + band)
        yy_b = np.linspace(-1.0, 1.0, y2 - y1, dtype=np.float32)[:, np.newaxis, np.newaxis]
        crease_mask = 1.0 - 0.16 * np.exp(-3.5 * (yy_b ** 2))
        out[y1:y2, :, :] = np.clip(out[y1:y2, :, :].astype(np.float32) * crease_mask, 0, 255).astype(np.uint8)

    # 6. Optical downscale -> upscale blur (low-res kiosk sensor)
    ds = prof["downscale"] * rng.uniform(0.92, 1.05)
    ds = max(0.35, min(0.98, ds))
    dw, dh = max(8, int(w * ds)), max(8, int(h * ds))
    out = cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)

    # 7. Defocus / motion Gaussian blur
    sigma = prof["blur_sigma"] * (0.65 if is_crop else 1.0)
    if sigma > 0.2:
        k = max(3, int(round(sigma * 3)) | 1)
        out = cv2.GaussianBlur(out, (k, k), sigma)

    # 8. Sensor noise
    noise_std = prof["noise_std"] * rng.uniform(0.75, 1.25)
    noise = np.random.normal(0.0, noise_std, out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 9. JPEG compression artifacts
    q = max(15, min(92, int(prof["jpeg_quality"] + rng.randint(-4, 4))))
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is not None:
            out = dec

    return out


def render_realistic_9pin_digit_crop(label: str, rng: random.Random) -> np.ndarray:
    """
    Synthesize a realistic 9-pin Epson dot-matrix numeric Qty crop with
    discrete pin impact dots, subtle vertical pin jitter, and paper texture.
    """
    h, w = 40, max(76, 26 * len(label) + 28)
    paper_base = rng.randint(215, 240)
    canvas = np.full((h, w), paper_base, dtype=np.float32)
    # Subtle paper fiber grain
    canvas += np.random.normal(0.0, 2.5, (h, w)).astype(np.float32)

    mask = np.zeros((h, w), dtype=np.uint8)
    font = rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX])
    fscale = rng.uniform(0.78, 0.96)
    thick = 2
    (tw, th), _ = cv2.getTextSize(label, font, fscale, thick)
    org_x = max(6, min(w - tw - 6, (w - tw) // 2 + rng.randint(-4, 4)))
    org_y = max(th + 4, min(h - 4, (h + th) // 2 + rng.randint(-2, 2)))
    cv2.putText(mask, label, (org_x, org_y), font, fscale, 255, thick, cv2.LINE_AA)

    # Convert solid stroke into 9-pin discrete dot-matrix impact points
    ink_dark = rng.randint(32, 95)
    pin_step_y = rng.choice([2, 3])
    pin_step_x = rng.choice([2, 3])
    ys, xs = np.where(mask > 80)
    for py, px in zip(ys, xs):
        if (py % pin_step_y == 0) and (px % pin_step_x == 0):
            # Impact dot with slight vertical ribbon bleed
            jy = min(h - 1, max(0, int(py) + rng.choice([0, 0, 1])))
            jx = min(w - 1, max(0, int(px)))
            dot_ink = ink_dark + rng.randint(-12, 18)
            cv2.circle(canvas, (jx, jy), 1, float(dot_ink), -1)

    bgr = cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return bgr


def build_progressive_burik_curriculum(
    clean_sheet_paths: List[str],
    output_dir: Optional[str] = None,
    real_self_learning_dir: Optional[str] = None,
    synthetic_per_level: int = 80,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate the complete Priority 4 Progressive Degradation ("Makin Burik") Dataset
    and run automated preprocessing recovery benchmarks across Levels 1..4.
    """
    rng = random.Random(seed)
    np.random.seed(seed)

    out_root = output_dir or os.path.join(BASE_DIR, "dataset", "curriculum_burik")
    sheets_dir = os.path.join(out_root, "sheets")
    crops_dir = os.path.join(out_root, "crops")
    os.makedirs(sheets_dir, exist_ok=True)
    os.makedirs(crops_dir, exist_ok=True)

    # 1. Degrade clean full Form 4T sheets across Levels 1..4 and benchmark preprocessor recovery
    sheet_benchmarks: List[Dict[str, Any]] = []
    for s_idx, sp in enumerate(clean_sheet_paths):
        if not os.path.isfile(sp):
            continue
        raw_img = cv2.imread(sp)
        if raw_img is None:
            continue
        upright, _ = auto_deskew_and_straighten(raw_img)
        base_q = assess_image_quality(upright)
        sheet_slug = f"sheet{s_idx + 1}"

        for lvl in (1, 2, 3, 4):
            deg = degrade_image(upright, level=lvl, rng=rng, is_crop=False)
            deg_q = assess_image_quality(deg)
            rec_img, rec_meta = auto_deskew_and_straighten(deg)
            enh_img = enhance_dotmatrix_for_stage1(rec_img)
            enh_q = assess_image_quality(enh_img)

            deg_fname = f"{sheet_slug}_{LEVEL_PROFILES[lvl]['name']}.jpg"
            cv2.imwrite(os.path.join(sheets_dir, deg_fname), deg, [cv2.IMWRITE_JPEG_QUALITY, 92])

            sheet_benchmarks.append({
                "sheet": os.path.basename(sp),
                "level": lvl,
                "level_name": LEVEL_PROFILES[lvl]["name"],
                "raw_sharpness": base_q["sharpness_laplacian"],
                "degraded_sharpness": deg_q["sharpness_laplacian"],
                "recovered_sharpness": enh_q["sharpness_laplacian"],
                "degraded_spread": deg_q["illumination_spread"],
                "recovered_spread": enh_q["illumination_spread"],
                "deskew_angle_applied": rec_meta["angle"],
                "quality_score_degraded": deg_q["quality_score"],
                "saved_path": f"sheets/{deg_fname}",
            })

    # 2. Build progressive "makin burik" labeled Qty crops (real self-learning + synthetic 9-pin)
    manifest: List[Dict[str, Any]] = []
    sl_dir = real_self_learning_dir or os.path.join(BASE_DIR, "dataset", "self_learning")
    sl_manifest = os.path.join(sl_dir, "labels.jsonl")
    real_count = 0

    if os.path.isfile(sl_manifest):
        with open(sl_manifest, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                lbl = "".join(ch for ch in str(rec.get("label_text") or rec.get("qty_value") or "") if ch.isdigit())
                rel = str(rec.get("sample_image_path") or "")
                img_p = os.path.join(sl_dir, rel)
                if not lbl or not os.path.isfile(img_p):
                    continue
                im = cv2.imread(img_p)
                if im is None or im.size == 0:
                    continue
                real_count += 1
                # Include original + 4 progressive burik levels per real operator crop
                for lvl in (0, 1, 2, 3, 4):
                    out_im = im if lvl == 0 else degrade_image(im, level=lvl, rng=rng, is_crop=True)
                    fname = f"real_{real_count:03d}_lvl{lvl}_lbl{lbl}.png"
                    cv2.imwrite(os.path.join(crops_dir, fname), out_im)
                    manifest.append({
                        "image_path": f"crops/{fname}",
                        "label": lbl,
                        "level": lvl,
                        "doc_id": str(rec.get("doc_id") or f"real_{real_count}"),
                        "source": "real_operator_crop",
                    })

    # Hard lookalike pairs + full 1..3 digit distribution for realistic 9-pin crops
    hard_numbers = [
        "1", "4", "7", "8", "10", "13", "15", "16", "17", "20", "21", "24", "25",
        "26", "27", "28", "30", "31", "32", "33", "34", "35", "36", "37", "43",
        "44", "45", "46", "47", "48", "49", "53", "55", "56", "58", "60", "61",
        "62", "63", "65", "66", "68", "74", "76", "77", "79", "80", "84", "85",
        "88", "89", "90", "97", "101", "110", "117", "162", "197", "204", "220",
        "246", "295", "897",
    ]
    syn_idx = 0
    for lvl in (1, 2, 3, 4):
        for k in range(synthetic_per_level):
            syn_idx += 1
            if k < len(hard_numbers):
                lbl = hard_numbers[k]
            else:
                lbl = str(rng.choice([rng.randint(1, 9), rng.randint(10, 99), rng.randint(100, 999)]))
            base_crop = render_realistic_9pin_digit_crop(lbl, rng)
            deg_crop = degrade_image(base_crop, level=lvl, rng=rng, is_crop=True)
            fname = f"syn9pin_{syn_idx:04d}_lvl{lvl}_lbl{lbl}.png"
            cv2.imwrite(os.path.join(crops_dir, fname), deg_crop)
            manifest.append({
                "image_path": f"crops/{fname}",
                "label": lbl,
                "level": lvl,
                "doc_id": f"syn_{((syn_idx - 1) // 16) + 1}",
                "source": "synthetic_9pin_dotmatrix",
            })

    manifest_path = os.path.join(out_root, "manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "output_dir": out_root,
        "total_crops": len(manifest),
        "real_base_crops": real_count,
        "synthetic_crops": syn_idx,
        "sheet_benchmarks": sheet_benchmarks,
    }
    with open(os.path.join(out_root, "benchmark_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


if __name__ == "__main__":
    default_sheets = [
        p for p in [
            os.path.join(BASE_DIR, "assets", "doc1_upright.jpg"),
            os.path.join(BASE_DIR, "assets", "doc2_upright.jpg"),
        ] if os.path.isfile(p)
    ]
    res = build_progressive_burik_curriculum(default_sheets)
    print(json.dumps(res, indent=2))
