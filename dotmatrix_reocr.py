"""
Dot-Matrix Restoration & Digit-Constrained Re-OCR (Tahap #1 + Priority 3 CTC Beam Search).

Runs purely locally using OpenCV + RapidOCR's neural recognizer (`text_rec`)
without invoking `text_det` or external APIs. Designed specifically for broken
Epson/dot-matrix receipt digits (e.g., `80` read as `'BO'`, `62` as `'B2'`, or
skipped low-contrast quantities) in Form 4T return documents.

Priority 3 Upgrade:
- Implements exact pure-NumPy CTC Prefix Beam Search (Top-K hypotheses) over
  digit-masked probability sequences `(T, 11)`, producing calibrated Top-1 vs
  Top-2 candidates and true probability margin for Quarantine & Total Solver.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any, Optional

import cv2
import numpy as np

_LOCAL_REC_SINGLETON = None
_VISION_ONNX_CACHE: dict[str, tuple[float, Any, float]] = {}
DEFAULT_VISION_ONNX_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "vision_crnn_burik",
    "digit_vision_crnn.onnx",
)


def preprocess_crop_for_vision_cnn(
    cell_img: np.ndarray,
    img_h: int = 32,
    img_w: int = 128,
) -> np.ndarray:
    """Normalize raw Qty crop to `(1, img_h, img_w)` float32 tensor in `[-1, 1]` preserving aspect ratio."""
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY) if cell_img.ndim == 3 else cell_img
    h, w = gray.shape[:2]
    scale = img_h / float(max(h, 1))
    new_w = max(4, min(img_w, int(round(w * scale))))
    resized = cv2.resize(
        gray,
        (new_w, img_h),
        interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA,
    )
    pad_val = int(np.percentile(resized, 88))
    canvas = np.full((img_h, img_w), pad_val, dtype=np.uint8)
    canvas[:, :new_w] = resized
    norm = (canvas.astype(np.float32) / 127.5) - 1.0
    return norm[np.newaxis, :, :]


def _get_vision_crnn_session(onnx_path: str) -> tuple[Any, float]:
    """Lazily load and mtime-cache `onnxruntime.InferenceSession` + calibrated weight."""
    mtime = os.path.getmtime(onnx_path)
    cached = _VISION_ONNX_CACHE.get(onnx_path)
    if cached is not None and cached[0] == mtime:
        return cached[1], cached[2]

    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    weight = 0.90
    meta_path = os.path.join(os.path.dirname(onnx_path), "vision_crnn_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            acc = float(meta.get("val_exact_acc", 0.0))
            # Scale vote strength smoothly with measured validation accuracy so
            # early checkpoints assist gently without overriding unanimous SVTR.
            weight = 1.20 if acc >= 0.75 else (0.75 if acc >= 0.50 else 0.35)
        except Exception:
            weight = 0.50

    _VISION_ONNX_CACHE[onnx_path] = (mtime, sess, weight)
    return sess, weight


def predict_with_vision_crnn_onnx(
    cell_img: np.ndarray,
    onnx_path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Run Priority 4 `DotMatrixVisionCRNN` ONNX inference + CTC Beam Search on a Qty crop."""
    target_path = onnx_path or DEFAULT_VISION_ONNX_PATH
    if not target_path or not os.path.isfile(target_path):
        return None
    try:
        sess, weight = _get_vision_crnn_session(target_path)
        inp = preprocess_crop_for_vision_cnn(cell_img)[np.newaxis, :, :, :]
        logits = sess.run(["logits"], {"input": inp})[0]
        shifted = logits[0] - np.max(logits[0], axis=-1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.maximum(np.sum(exp_l, axis=-1, keepdims=True), 1e-12)
        hyps = ctc_prefix_beam_search(probs, blank_idx=0, beam_width=6, top_k=3)
        best_txt, best_conf = hyps[0] if hyps else ("", 0.0)
        val = int(best_txt) if best_txt and len(best_txt) <= 5 and int(best_txt) > 0 else None
        return {
            "value": val,
            "digit_text": best_txt,
            "conf": round(float(best_conf), 4),
            "beam_top_k": hyps,
            "weight": weight,
        }
    except Exception:
        return None


def _get_default_text_rec():
    """Lazily obtain a local RapidOCR TextRecognizer instance if caller omitted one."""
    global _LOCAL_REC_SINGLETON
    if _LOCAL_REC_SINGLETON is not None:
        return _LOCAL_REC_SINGLETON
    try:
        from ocr_engine import RAPID_OCR_ENGINE

        if RAPID_OCR_ENGINE is not None and hasattr(RAPID_OCR_ENGINE, "text_rec"):
            _LOCAL_REC_SINGLETON = RAPID_OCR_ENGINE.text_rec
            return _LOCAL_REC_SINGLETON
    except Exception:
        pass
    try:
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR()
        _LOCAL_REC_SINGLETON = engine.text_rec
        return _LOCAL_REC_SINGLETON
    except Exception:
        return None


def get_digit_allowed_indices(character_list: list[str] | tuple[str, ...]) -> list[int]:
    """
    Return CTC character indices permitted for Qty digit decoding:
    index `0` ('blank') plus indices for ASCII digits `'0'`..`'9'`.
    """
    if not character_list:
        raise ValueError("character_list cannot be empty")

    blank_idx = 0
    if "blank" in character_list:
        blank_idx = character_list.index("blank")

    allowed = [blank_idx]
    for digit in "0123456789":
        if digit not in character_list:
            raise ValueError(f"Digit '{digit}' missing from OCR character list")
        allowed.append(character_list.index(digit))
    return allowed


def _log_add_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_prefix_beam_search(
    probs_tc: np.ndarray,
    digits: str = "0123456789",
    blank_idx: int = 0,
    beam_width: int = 6,
    top_k: int = 3,
    temperature: float = 1.0,
) -> list[tuple[str, float]]:
    """
    Priority 3: Exact CTC Prefix Beam Search on a `(T, 11)` digit-masked
    probability matrix where column `blank_idx` (0) is CTC blank and columns
    `1..10` correspond to `'0'..'9'`.

    Returns up to `top_k` non-empty `(digit_string, calibrated_prob)` tuples
    sorted descending by sequence probability.
    """
    arr = np.asarray(probs_tc, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 11:
        return []

    # Renormalize masked probabilities per timestep with optional temperature scaling
    arr = np.clip(arr, 1e-9, 1.0)
    if temperature != 1.0 and temperature > 0:
        log_a = np.log(arr) / float(temperature)
        log_a -= np.max(log_a, axis=-1, keepdims=True)
        arr = np.exp(log_a)
    row_sums = np.sum(arr, axis=-1, keepdims=True)
    arr = arr / np.maximum(row_sums, 1e-12)
    log_probs = np.log(np.clip(arr, 1e-12, 1.0))

    # beam maps prefix tuple[int, ...] -> (log_p_blank, log_p_non_blank)
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}
    T, C = log_probs.shape

    for t in range(T):
        next_beam: dict[tuple[int, ...], tuple[float, float]] = defaultdict(
            lambda: (-math.inf, -math.inf)
        )
        lp_t = log_probs[t]
        p_blank_t = float(lp_t[blank_idx])

        for prefix, (p_b, p_nb) in beam.items():
            p_total = _log_add_exp(p_b, p_nb)

            # 1. Extend with blank
            nb_b, nb_nb = next_beam[prefix]
            next_beam[prefix] = (_log_add_exp(nb_b, p_total + p_blank_t), nb_nb)

            # 2. Extend with each digit class 1..10
            last_ch = prefix[-1] if prefix else -1
            for c in range(1, min(C, 11)):
                p_c = float(lp_t[c])
                if p_c < -9.5:  # prune negligible transitions (< 7e-5)
                    continue
                if c == last_ch:
                    # Repeated symbol without intervening blank stays on same prefix
                    nb_b, nb_nb = next_beam[prefix]
                    next_beam[prefix] = (nb_b, _log_add_exp(nb_nb, p_nb + p_c))
                    # Repeated symbol after blank extends prefix
                    if p_b > -math.inf:
                        new_pref = prefix + (c,)
                        eb_b, eb_nb = next_beam[new_pref]
                        next_beam[new_pref] = (eb_b, _log_add_exp(eb_nb, p_b + p_c))
                else:
                    new_pref = prefix + (c,)
                    eb_b, eb_nb = next_beam[new_pref]
                    next_beam[new_pref] = (eb_b, _log_add_exp(eb_nb, p_total + p_c))

        # Prune to top beam_width prefixes
        sorted_items = sorted(
            next_beam.items(),
            key=lambda kv: _log_add_exp(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beam = dict(sorted_items)

    # Convert top non-empty hypotheses to strings and length-normalized probabilities
    scored: list[tuple[str, float]] = []
    for prefix, (p_b, p_nb) in beam.items():
        if not prefix:
            continue
        seq_logp = _log_add_exp(p_b, p_nb)
        # Convert sequence log-prob to calibrated [0..1] probability
        prob = math.exp(min(0.0, seq_logp))
        text = "".join(digits[c - 1] for c in prefix if 1 <= c <= len(digits))
        if text:
            scored.append((text, round(float(prob), 4)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def _to_grayscale(cell_img: np.ndarray) -> np.ndarray:
    if cell_img is None or not isinstance(cell_img, np.ndarray) or cell_img.size == 0:
        raise ValueError("cell_img must be a non-empty numpy.ndarray")
    if cell_img.ndim == 2:
        return cell_img.copy()
    if cell_img.ndim == 3 and cell_img.shape[2] == 4:
        return cv2.cvtColor(cell_img, cv2.COLOR_BGRA2GRAY)
    if cell_img.ndim == 3 and cell_img.shape[2] >= 3:
        return cv2.cvtColor(cell_img[:, :, :3], cv2.COLOR_BGR2GRAY)
    return cell_img.squeeze()


def _has_meaningful_ink(gray: np.ndarray) -> bool:
    """
    Detect whether the cropped Qty cell actually contains ink strokes rather than
    flat empty paper (prevents CLAHE/Otsu from amplifying sensor noise into `'1'`).
    """
    if gray.size == 0:
        return False
    p95 = float(np.percentile(gray, 95))
    p5 = float(np.percentile(gray, 5))
    std = float(np.std(gray))
    min_val = float(np.min(gray))
    median_val = float(np.median(gray))
    return (p95 - p5) >= 18.0 or std >= 6.0 or (median_val - min_val) >= 35.0


def _resize_to_target_height(gray: np.ndarray, target_height: int = 48) -> np.ndarray:
    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return gray
    if h == target_height:
        return gray
    scale = target_height / float(h)
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(gray, (max(1, int(round(w * scale))), target_height), interpolation=interp)


def _pad_horizontal_bgr(gray: np.ndarray, pad_x: int = 6, border_val: Optional[int] = None) -> np.ndarray:
    if border_val is None:
        padded = cv2.copyMakeBorder(gray, 0, 0, pad_x, pad_x, cv2.BORDER_REPLICATE)
    else:
        padded = cv2.copyMakeBorder(
            gray, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=int(border_val)
        )
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def _morph_close_ink(gray: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    """
    Invert grayscale (so dark ribbon ink is bright foreground), close dot-matrix
    pin gaps using an elliptical structuring element, then invert back cleanly.
    """
    inv = 255 - gray
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ksize)
    closed_inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel)
    return 255 - closed_inv


def _trim_to_ink_bbox(gray: np.ndarray, pad_y: int = 3, pad_x: int = 8) -> np.ndarray:
    """
    Tightly trims outer blank paper margin around ink strokes inside loose column-band
    crops so SVTR receives full-height glyphs rather than squashed whitespace.
    """
    h, w = gray.shape[:2]
    paper = float(np.percentile(gray, 88))
    dark_thresh = max(35.0, paper - 25.0)
    ys, xs = np.where(gray < dark_thresh)
    if len(ys) < 6:
        return gray
    y1 = max(0, int(ys.min()) - pad_y)
    y2 = min(h, int(ys.max()) + pad_y + 1)
    x1 = max(0, int(xs.min()) - pad_x)
    x2 = min(w, int(xs.max()) + pad_x + 1)
    if (y2 - y1) >= 14 and (x2 - x1) >= 8:
        return gray[y1:y2, x1:x2]
    return gray


def restore_dotmatrix_variants(cell_img: np.ndarray, target_height: int = 48) -> list[tuple[str, np.ndarray]]:
    """
    Generate complementary SVTR-calibrated (`height=48px`, no vertical squash)
    restoration variants for a dot-matrix Qty cell crop:
    1. `orig_clean`: Aspect-normalized clean grayscale + 6px horizontal margin.
    2. `morph_light`: Mild elliptical MORPH_CLOSE `(3, 3)` at 48px height to connect fine pins.
    3. `morph_strong_clahe`: Stronger elliptical MORPH_CLOSE `(5, 5)` + CLAHE contrast boost.
    4. `binary_otsu_close`: CLAHE + Otsu binarization + MORPH_CLOSE `(5, 5)` + anti-aliasing blur.
    """
    gray = _to_grayscale(cell_img)
    has_ink = _has_meaningful_ink(gray)
    trimmed = _trim_to_ink_bbox(gray) if has_ink else gray
    up48 = _resize_to_target_height(trimmed, target_height=target_height)

    v_orig = _pad_horizontal_bgr(up48, pad_x=6, border_val=None)

    if not has_ink:
        return [
            ("orig_clean", v_orig),
            ("morph_light", v_orig.copy()),
            ("morph_strong_clahe", v_orig.copy()),
        ]

    morph_light = _morph_close_ink(up48, (3, 3))
    v_light = _pad_horizontal_bgr(morph_light, pad_x=6, border_val=None)

    morph_strong = _morph_close_ink(up48, (5, 5))
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(4, 4))
    strong_clahe = clahe.apply(morph_strong)
    v_strong = _pad_horizontal_bgr(strong_clahe, pad_x=6, border_val=None)

    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(up48)
    _, th_inv = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    th_closed = cv2.morphologyEx(th_inv, cv2.MORPH_CLOSE, bin_kernel)
    bin_smooth = cv2.GaussianBlur(255 - th_closed, (3, 3), 0.6)
    v_binary = _pad_horizontal_bgr(bin_smooth, pad_x=6, border_val=255)

    return [
        ("orig_clean", v_orig),
        ("morph_light", v_light),
        ("morph_strong_clahe", v_strong),
        ("binary_otsu_close", v_binary),
    ]


def _run_digit_constrained_rec_beam(
    variant_images: list[np.ndarray],
    text_rec: Any,
    top_k: int = 3,
    return_raw_preds: bool = False,
):
    """
    Priority 3: Invoke RapidOCR `text_rec.session` in a single batch, slice
    ONLY `[blank, '0'..'9']` class probabilities, and decode Top-K hypotheses
    via exact CTC Prefix Beam Search.
    """
    if text_rec is None or not variant_images:
        return [[] for _ in variant_images]

    char_list = getattr(getattr(text_rec, "postprocess_op", None), "character", None)
    if not char_list:
        return [[] for _ in variant_images]

    allowed_indices = get_digit_allowed_indices(char_list)

    max_wh_ratio = text_rec.rec_image_shape[2] / float(text_rec.rec_image_shape[1])
    norm_img_list = []
    for img in variant_images:
        h, w = img.shape[:2]
        wh_ratio = w / float(max(h, 1))
        max_wh_ratio = max(max_wh_ratio, wh_ratio)

    for img in variant_images:
        norm_img = text_rec.resize_norm_img(img, max_wh_ratio)
        norm_img_list.append(norm_img[np.newaxis, :])

    norm_img_batch = np.concatenate(norm_img_list, axis=0)
    raw_out = text_rec.session(norm_img_batch)
    preds = raw_out[0] if isinstance(raw_out, (list, tuple)) else raw_out
    if preds.ndim == 2:
        preds = preds[np.newaxis, :, :]  # Shape: (B, T, num_classes)

    # Extract compact (B, T, 11) digit-only probability tensor
    digit_probs = preds[:, :, allowed_indices]

    beam_outputs: list[list[tuple[str, float]]] = []
    for b_idx in range(digit_probs.shape[0]):
        hyps = ctc_prefix_beam_search(digit_probs[b_idx], blank_idx=0, beam_width=6, top_k=top_k)
        beam_outputs.append(hyps)
    if return_raw_preds:
        return beam_outputs, preds
    return beam_outputs


def _run_digit_constrained_rec(
    variant_images: list[np.ndarray],
    text_rec: Any,
) -> list[tuple[str, float]]:
    """Backward-compatible top-1 wrapper over `_run_digit_constrained_rec_beam`."""
    beam_res = _run_digit_constrained_rec_beam(variant_images, text_rec, top_k=1)
    return [(hyps[0][0], hyps[0][1]) if hyps else ("", 0.0) for hyps in beam_res]


def _estimate_ink_aspect_ratio(gray: np.ndarray) -> float:
    """Estimate foreground ink width/height aspect ratio so wide 2+ digit crops aren't collapsed to '8'."""
    if gray.size == 0:
        return 1.0
    p10, p90 = np.percentile(gray, [10, 90])
    thresh = p10 + (p90 - p10) * 0.45
    ys, xs = np.where(gray < thresh)
    if len(xs) < 12:
        return 1.0
    ih = max(1, int(ys.max() - ys.min() + 1))
    iw = max(1, int(xs.max() - xs.min() + 1))
    return float(iw / ih)


def recognize_qty_crop_digits(
    cell_img: np.ndarray,
    text_rec: Any = None,
    max_reasonable_qty: int = 99999,
    custom_model_dir: Optional[str] = None,
    vision_onnx_path: Optional[str] = None,
    expected_min_digits: int = 1,
) -> dict[str, Any]:
    """
    Perform Stage-2 dot-matrix restoration + digit-only CTC Beam Search Re-OCR
    on a Qty cell crop. Automatically consults an active fine-tuned custom
    Mini-CRNN if present and Priority 4 Vision-CRNN ONNX when exported.
    """
    gray = _to_grayscale(cell_img)
    if not _has_meaningful_ink(gray):
        return {
            "value": None,
            "digit_text": "",
            "conf": 0.0,
            "margin": 0.0,
            "candidates": [],
            "candidate_confs": [],
            "variant_results": [],
            "unanimous": False,
            "strong_consensus": False,
            "agree_count": 0,
            "agree_weight_ratio": 0.0,
            "used_custom_model": False,
        }

    ink_aspect = _estimate_ink_aspect_ratio(gray)
    eff_min_digits = max(int(expected_min_digits), 2 if ink_aspect >= 1.55 else 1)

    rec = text_rec if text_rec is not None else _get_default_text_rec()
    variants = restore_dotmatrix_variants(cell_img)
    variant_names = [name for name, _ in variants]
    variant_imgs = [img for _, img in variants]

    raw_svtr_preds = None
    if rec is not None:
        beam_res = _run_digit_constrained_rec_beam(
            variant_imgs, rec, top_k=3, return_raw_preds=True
        )
        if isinstance(beam_res, tuple) and len(beam_res) == 2:
            beam_decoded, raw_svtr_preds = beam_res
        else:
            beam_decoded, raw_svtr_preds = beam_res, None
    else:
        beam_decoded = [[] for _ in variant_imgs]

    variant_weights = {
        "orig_clean": 1.0,
        "morph_light": 1.06,
        "morph_strong_clahe": 1.14,
        "binary_otsu_close": 1.04,
        "custom_crnn_finetuned": 1.25,
    }

    variant_results = []
    score_by_val: dict[int, float] = defaultdict(float)
    top1_weight_by_val: dict[int, float] = defaultdict(float)
    best_conf_by_val: dict[int, float] = defaultdict(float)
    text_by_val: dict[int, str] = {}

    def _eff_weight(val_int: int, base_w: float) -> float:
        # Guard against narrow/merged dot-matrix 2-digit crops collapsing to single-digit '8'
        if eff_min_digits >= 2 and val_int == 8:
            return base_w * 0.45
        return base_w

    for name, hyps in zip(variant_names, beam_decoded):
        dtext, conf = hyps[0] if hyps else ("", 0.0)
        parsed_val: Optional[int] = None
        if dtext and len(dtext) <= 5:
            val_int = int(dtext)
            if 0 < val_int <= max_reasonable_qty:
                parsed_val = val_int

        variant_results.append({
            "variant": name,
            "text": dtext,
            "value": parsed_val,
            "conf": round(conf, 4),
            "beam_top_k": hyps,
        })

        base_w = variant_weights.get(name, 1.0)
        if parsed_val is not None and conf >= 0.25:
            top1_weight_by_val[parsed_val] += conf * _eff_weight(parsed_val, base_w)
        # Aggregate both Top-1 and runner-up beam hypotheses cleanly
        for rank_idx, (h_txt, h_conf) in enumerate(hyps):
            if not h_txt or len(h_txt) > 5:
                continue
            h_val = int(h_txt)
            if not (0 < h_val <= max_reasonable_qty):
                continue
            min_thresh = 0.25 if rank_idx == 0 else 0.08
            if h_conf >= min_thresh:
                rank_decay = 1.0 if rank_idx == 0 else 0.72
                w_eff = _eff_weight(h_val, base_w)
                score_by_val[h_val] += h_conf * w_eff * rank_decay
                if h_conf > best_conf_by_val[h_val]:
                    best_conf_by_val[h_val] = h_conf
                    text_by_val[h_val] = h_txt

    # Consult active custom Mini-CRNN if trained by operator
    used_custom_model = False
    try:
        from crnn_digit_trainer import predict_with_custom_crnn

        pre_preds = None
        if raw_svtr_preds is not None:
            pick = [i for i, n in enumerate(variant_names) if n in ("morph_strong_clahe", "orig_clean")]
            if pick:
                pre_preds = raw_svtr_preds[pick]
        custom_pred = predict_with_custom_crnn(
            cell_img, model_dir=custom_model_dir, require_active=True, text_rec=rec, precomputed_svtr_preds=pre_preds
        )
        if custom_pred is not None:
            used_custom_model = True
            c_val = custom_pred.get("value")
            c_txt = custom_pred.get("digit_text", "")
            c_conf = float(custom_pred.get("conf", 0.0))
            if c_val is not None and c_val > max_reasonable_qty:
                c_val = None

            variant_results.append({
                "variant": "custom_crnn_finetuned",
                "text": c_txt,
                "value": c_val,
                "conf": round(c_conf, 4),
                "beam_top_k": custom_pred.get("beam_top_k", []),
            })

            if c_val is not None and c_conf >= 0.40:
                w_c = _eff_weight(c_val, variant_weights["custom_crnn_finetuned"])
                score_by_val[c_val] += c_conf * w_c
                top1_weight_by_val[c_val] += c_conf * w_c
                if c_conf > best_conf_by_val[c_val]:
                    best_conf_by_val[c_val] = c_conf
                    text_by_val[c_val] = c_txt
    except Exception:
        pass

    # Consult Priority 4 Vision-Backbone ONNX CRNN ("Makin Burik" specialist) if exported
    used_vision_onnx = False
    vision_pred = predict_with_vision_crnn_onnx(cell_img, onnx_path=vision_onnx_path)
    if vision_pred is not None:
        used_vision_onnx = True
        v_val = vision_pred.get("value")
        v_txt = vision_pred.get("digit_text", "")
        v_conf = float(vision_pred.get("conf", 0.0))
        if v_val is not None and v_val > max_reasonable_qty:
            v_val = None
        variant_results.append({
            "variant": "vision_crnn_burik_onnx",
            "text": v_txt,
            "value": v_val,
            "conf": round(v_conf, 4),
            "beam_top_k": vision_pred.get("beam_top_k", []),
        })
        if v_val is not None and v_conf >= 0.45:
            v_weight = _eff_weight(v_val, float(vision_pred.get("weight", 0.50)))
            score_by_val[v_val] += v_conf * v_weight
            top1_weight_by_val[v_val] += v_conf * v_weight
            if v_conf > best_conf_by_val[v_val]:
                best_conf_by_val[v_val] = v_conf
                text_by_val[v_val] = v_txt

    if not score_by_val:
        return {
            "value": None,
            "digit_text": "",
            "conf": 0.0,
            "margin": 0.0,
            "candidates": [],
            "candidate_confs": [],
            "variant_results": variant_results,
            "unanimous": False,
            "strong_consensus": False,
            "agree_count": 0,
            "agree_weight_ratio": 0.0,
            "used_custom_model": used_custom_model,
            "used_vision_crnn_onnx": used_vision_onnx,
        }

    ranked_vals = sorted(
        score_by_val.keys(),
        key=lambda v: (score_by_val[v], best_conf_by_val[v]),
        reverse=True,
    )
    top_val = ranked_vals[0]
    valid_preds = [vr["value"] for vr in variant_results if vr["value"] is not None]
    unanimous = len(valid_preds) >= 2 and len(set(valid_preds)) == 1

    # Calibrate reported confidence & weighted consensus using ensemble agreement
    top_conf = best_conf_by_val[top_val]
    agree_count = sum(1 for v in valid_preds if v == top_val)
    total_top1_w = sum(top1_weight_by_val.values())
    agree_weight_ratio = round(
        top1_weight_by_val.get(top_val, 0.0) / float(max(1e-6, total_top1_w)),
        4,
    ) if total_top1_w > 0 else 0.0

    if agree_count >= 4 and top_conf >= 0.78:
        final_conf = min(0.99, round(max(top_conf, 0.92 + 0.015 * (agree_count - 4)), 4))
    elif agree_count >= 3 and top_conf >= 0.70:
        final_conf = min(0.99, round(max(top_conf, 0.88 + 0.02 * (agree_count - 2)), 4))
    else:
        final_conf = round(top_conf, 4)

    strong_consensus = bool(
        unanimous
        or (agree_count >= 3 and agree_weight_ratio >= 0.68 and final_conf >= 0.85)
    )

    top_cands = ranked_vals[:4]
    cand_confs = [
        final_conf if i == 0 else round(best_conf_by_val[v], 4)
        for i, v in enumerate(top_cands)
    ]
    if len(cand_confs) >= 2:
        raw_margin = max(0.0, cand_confs[0] - cand_confs[1])
        score_ratio_margin = (score_by_val[top_cands[0]] - score_by_val[top_cands[1]]) / max(1e-6, score_by_val[top_cands[0]])
        margin = round(max(raw_margin, score_ratio_margin * 0.55) if strong_consensus else raw_margin, 4)
    else:
        margin = 1.0

    return {
        "value": top_val,
        "digit_text": text_by_val.get(top_val, str(top_val)),
        "conf": final_conf,
        "margin": margin,
        "candidates": top_cands,
        "candidate_confs": cand_confs,
        "variant_results": variant_results,
        "unanimous": unanimous,
        "strong_consensus": strong_consensus,
        "agree_count": agree_count,
        "agree_weight_ratio": agree_weight_ratio,
        "used_custom_model": used_custom_model,
        "used_vision_crnn_onnx": used_vision_onnx,
    }
