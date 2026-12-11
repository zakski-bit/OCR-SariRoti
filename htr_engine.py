"""
Hybrid Dual-Track HTR (Handwritten Text Recognition) Router for Form 4T.

ZERO CATASTROPHIC FORGETTING DESIGN:
- Track 1 (Primary Dot-Matrix): RapidOCR PP-OCRv4 + SVTR-Adapter + Vision-CRNN stays 100% UNTOUCHED.
- Track 2 (Handwriting Fallback): Separate ONNX models (`htr_line_crnn.onnx` & `digit_htr_crnn.onnx`)
  are invoked ONLY when:
    1. A row is detected in the handwritten addendum zone below the printed table (above signatures), OR
    2. Stage-1 PP-OCRv4 confidence is low (< 0.78) or fails catalog matching, OR
    3. A Qty cell shows continuous pen strokes / low dot-matrix confidence.

If HTR ONNX files are not yet trained/present, every function degrades gracefully to no-op.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HTR_DIR = os.path.join(BASE_DIR, "models", "htr_offline")

HTR_LINE_ALPHABET = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/-:."
HTR_DIGIT_ALPHABET = "0123456789"

_HTR_LINE_SESS = None
_HTR_DIGIT_SESS = None


def _load_ort_session(onnx_path: str):
    if not os.path.isfile(onnx_path):
        return None
    try:
        import onnxruntime as ort
        return ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    except Exception:
        return None


def get_htr_status(model_dir: Optional[str] = None) -> Dict[str, Any]:
    m_dir = model_dir or DEFAULT_HTR_DIR
    line_p = os.path.join(m_dir, "htr_line_crnn.onnx")
    digit_p = os.path.join(m_dir, "digit_htr_crnn.onnx")
    return {
        "model_dir": m_dir,
        "htr_line_ready": os.path.isfile(line_p),
        "htr_digit_ready": os.path.isfile(digit_p),
        "htr_line_path": line_p,
        "htr_digit_path": digit_p,
    }


def preprocess_htr_crop(img_bgr: np.ndarray, target_h: int = 48, target_w: int = 384) -> np.ndarray:
    """
    Aspect-ratio preserving grayscale normalization to (1, 1, target_h, target_w) in [-1, 1],
    enhancing blue/black ballpoint pen strokes cleanly without erasing faint ink.
    """
    if img_bgr.ndim == 3:
        # Use min-channel luminance boost so blue ballpoint ink has high contrast on white paper
        b, g, r = cv2.split(img_bgr)
        gray = np.minimum(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), np.minimum(r, g))
    else:
        gray = img_bgr.copy()

    h, w = gray.shape[:2]
    scale = target_h / float(max(h, 1))
    new_w = max(4, min(target_w, int(round(w * scale))))
    resized = cv2.resize(gray, (new_w, target_h), interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA)

    pad_val = int(np.percentile(resized, 88))
    canvas = np.full((target_h, target_w), pad_val, dtype=np.uint8)
    canvas[:, :new_w] = resized
    norm = (canvas.astype(np.float32) / 127.5) - 1.0
    return norm[np.newaxis, np.newaxis, :, :]


def _decode_ctc_softmax(logits_tc: np.ndarray, alphabet: str) -> Tuple[str, float, float]:
    """Numerically stable Softmax + greedy CTC decode returning `(text, mean_conf, min_margin)`."""
    if logits_tc.ndim != 2 or logits_tc.shape[0] == 0:
        return "", 0.0, 0.0
    shifted = logits_tc - np.max(logits_tc, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)

    chars: List[str] = []
    confs: List[float] = []
    min_margin = 1.0
    prev_idx = 0

    for t in range(probs.shape[0]):
        row = probs[t]
        order = np.argsort(row)[::-1]
        best_idx = int(order[0])
        best_p = float(row[best_idx])
        second_p = float(row[int(order[1])]) if len(order) > 1 else 0.0
        if best_idx != 0 and best_idx != prev_idx and (best_idx - 1) < len(alphabet):
            chars.append(alphabet[best_idx - 1])
            confs.append(best_p)
            min_margin = min(min_margin, max(0.0, best_p - second_p))
        prev_idx = best_idx

    if not chars:
        return "", 0.0, 0.0
    return "".join(chars).strip(), round(float(np.mean(confs)), 4), round(float(min_margin), 4)


def _decode_ctc_nbest(logits_tc: np.ndarray, alphabet: str, n_best: int = 5, beam_width: int = 8) -> List[Tuple[str, float]]:
    """
    CTC prefix beam search returning up to `n_best` distinct `(text, prob)` hypotheses
    sorted by descending probability (prob normalized over surviving beam mass).

    Powers total-constrained Qty reconciliation: the greedy top-1 reading is often
    wrong on cursive pen strokes (7<->1, 3<->8), but the correct reading usually sits
    in the top-N beam, where `solve_total_discrepancy` can pick it up.
    """
    if logits_tc.ndim != 2 or logits_tc.shape[0] == 0:
        return []
    shifted = logits_tc - np.max(logits_tc, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.maximum(np.sum(exps, axis=-1, keepdims=True), 1e-12)
    num_classes = probs.shape[1]
    blank_idx = 0
    # Alphabet lookup: ONNX class index -> character ("" for out-of-alphabet classes).
    idx_to_ch = {c + 1: alphabet[c] for c in range(len(alphabet))}

    # Beam entry: prefix tuple -> [P(prefix ends in blank), P(prefix ends in char)]
    beams: Dict[Tuple[str, ...], List[float]] = {(): [1.0, 0.0]}
    keep = max(1, beam_width) * 4

    for t in range(probs.shape[0]):
        pt = probs[t]
        p_blank_t = float(pt[blank_idx])
        next_beams: Dict[Tuple[str, ...], List[float]] = {}
        for prefix, (p_b, p_nb) in beams.items():
            if p_b + p_nb <= 0.0:
                continue
            # Blank extension keeps the prefix as-is.
            e = next_beams.setdefault(prefix, [0.0, 0.0])
            e[0] += (p_b + p_nb) * p_blank_t
            last_ch = prefix[-1] if prefix else None
            for c in range(1, num_classes):
                p_c = float(pt[c])
                if p_c < 1e-9:
                    continue
                ch = idx_to_ch.get(c)
                if ch is None:
                    continue
                if ch == last_ch:
                    # Repeating the last char from a char-end state merges back into the
                    # same prefix; only the blank-end mass emits a NEW occurrence.
                    e[1] += p_nb * p_c
                    e2 = next_beams.setdefault(prefix + (ch,), [0.0, 0.0])
                    e2[1] += p_b * p_c
                else:
                    e2 = next_beams.setdefault(prefix + (ch,), [0.0, 0.0])
                    e2[1] += (p_b + p_nb) * p_c
        if len(next_beams) > keep:
            top = sorted(next_beams.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:keep]
            next_beams = dict(top)
        beams = next_beams

    total_mass = sum(p_b + p_nb for p_b, p_nb in beams.values())
    if total_mass <= 0.0:
        return []
    hypotheses = [
        ("".join(prefix).strip(), (p_b + p_nb) / total_mass)
        for prefix, (p_b, p_nb) in beams.items()
        if prefix
    ]
    hypotheses.sort(key=lambda hp: hp[1], reverse=True)

    deduped: List[Tuple[str, float]] = []
    seen: set = set()
    for text, prob in hypotheses:
        if text in seen:
            continue
        seen.add(text)
        deduped.append((text, round(float(prob), 6)))
        if len(deduped) >= max(1, int(n_best)):
            break
    return deduped


def _has_visible_ink(crop_bgr: np.ndarray) -> bool:
    """Guard against blank paper cells hallucinating digits/text in CTC CRNN."""
    if crop_bgr is None or crop_bgr.size == 0:
        return False
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    return float(np.std(gray)) >= 6.0 and int(np.max(gray) - np.min(gray)) >= 25


def recognize_handwritten_line(crop_bgr: np.ndarray, model_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Run Track-2 offline HTR Line CRNN (`htr_line_crnn.onnx`) on a product name / handwritten strip."""
    global _HTR_LINE_SESS
    if not _has_visible_ink(crop_bgr):
        return None
    m_dir = model_dir or DEFAULT_HTR_DIR
    if _HTR_LINE_SESS is None:
        _HTR_LINE_SESS = _load_ort_session(os.path.join(m_dir, "htr_line_crnn.onnx"))
    if _HTR_LINE_SESS is None:
        return None

    x = preprocess_htr_crop(crop_bgr, target_h=48, target_w=384)
    in_name = _HTR_LINE_SESS.get_inputs()[0].name
    logits = _HTR_LINE_SESS.run(None, {in_name: x})[0][0]
    text, conf, margin = _decode_ctc_softmax(logits, HTR_LINE_ALPHABET)
    return {"text": text, "conf": conf, "margin": margin, "engine": "htr_line_crnn_onnx"}


def recognize_handwritten_digits(crop_bgr: np.ndarray, model_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Run Track-2 offline HTR Digit CRNN (`digit_htr_crnn.onnx`) on a handwritten Qty cell."""
    global _HTR_DIGIT_SESS
    if not _has_visible_ink(crop_bgr):
        return None
    m_dir = model_dir or DEFAULT_HTR_DIR
    if _HTR_DIGIT_SESS is None:
        _HTR_DIGIT_SESS = _load_ort_session(os.path.join(m_dir, "digit_htr_crnn.onnx"))
    if _HTR_DIGIT_SESS is None:
        return None

    x = preprocess_htr_crop(crop_bgr, target_h=32, target_w=128)
    in_name = _HTR_DIGIT_SESS.get_inputs()[0].name
    logits = _HTR_DIGIT_SESS.run(None, {in_name: x})[0][0]
    text, conf, margin = _decode_ctc_softmax(logits, HTR_DIGIT_ALPHABET)
    digits = "".join(ch for ch in text if ch.isdigit())
    val = int(digits) if digits and len(digits) <= 5 and int(digits) > 0 else None
    return {
        "value": val,
        "digit_text": digits,
        "conf": conf,
        "margin": margin,
        "engine": "digit_htr_crnn_onnx",
    }


def recognize_handwritten_digits_nbest(
    crop_bgr: np.ndarray,
    model_dir: Optional[str] = None,
    n_best: int = 4,
) -> List[Dict[str, Any]]:
    """
    N-best variant of `recognize_handwritten_digits` via CTC prefix beam search.
    Returns ranked hypotheses `{"value", "digit_text", "prob", "engine"}` (value may
    be None for non-numeric readings) so total-constrained reconciliation can swap
    an ambiguous handwritten Qty to the reading that matches the declared total.
    """
    global _HTR_DIGIT_SESS
    if not _has_visible_ink(crop_bgr):
        return []
    m_dir = model_dir or DEFAULT_HTR_DIR
    if _HTR_DIGIT_SESS is None:
        _HTR_DIGIT_SESS = _load_ort_session(os.path.join(m_dir, "digit_htr_crnn.onnx"))
    if _HTR_DIGIT_SESS is None:
        return []

    x = preprocess_htr_crop(crop_bgr, target_h=32, target_w=128)
    in_name = _HTR_DIGIT_SESS.get_inputs()[0].name
    logits = _HTR_DIGIT_SESS.run(None, {in_name: x})[0][0]
    hyps = _decode_ctc_nbest(logits, HTR_DIGIT_ALPHABET, n_best=max(1, int(n_best)))

    out: List[Dict[str, Any]] = []
    for text, prob in hyps:
        digits = "".join(ch for ch in text if ch.isdigit())
        val = int(digits) if digits and len(digits) <= 5 and int(digits) > 0 else None
        out.append({
            "value": val,
            "digit_text": digits,
            "prob": float(prob),
            "engine": "digit_htr_crnn_onnx_nbest",
        })
        if len(out) >= max(1, int(n_best)):
            break
    return out


def is_likely_ballpoint_handwriting(crop_bgr: np.ndarray) -> bool:
    """
    Lightweight heuristic to detect blue/dark continuous ballpoint pen strokes
    vs. uniform grey dot-matrix impact pins (triggers Track-2 HTR fallback).
    """
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3:
        return False
    b, g, r = cv2.split(crop_bgr)
    # Blue ballpoint ink stands out strongly on (B - R) channel
    blue_excess = b.astype(np.int16) - r.astype(np.int16)
    blue_ratio = float(np.mean(blue_excess > 24))
    return blue_ratio > 0.008
