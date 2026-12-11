"""
Dot-Matrix OCR Engine & Layout Analysis Module
Handles:
1. Table/Row segmentation and cell coordinate computation.
2. High-resolution crop generation for each row and qty cell.
3. Dot-matrix impact numeral classifier with candidate beam scores.
4. Quarantine thresholding (<15% confidence margin between top-2 candidates).
5. Evaluation metrics (CER via Levenshtein edit distance, Exact Match for PLU/Qty).
6. Structured Audit Log (JSONL) persistence.
"""

import os
import re
import json
import datetime
from typing import List, Tuple
import cv2
import numpy as np

from htr_engine import (
    is_likely_ballpoint_handwriting,
    recognize_handwritten_digits,
    recognize_handwritten_digits_nbest,
    recognize_handwritten_line,
)

def segment_table_rows(image_path, expected_rows=37):
    """
    Computes exact bounding boxes [ymin, ymax, xmin, xmax] for all rows in the document.
    Calibrated for Form 4T Retur layout (1024x768 upright).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
    
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image at {image_path}")
    
    h, w = img.shape[:2]
    
    # Calibration anchors for Form 4T
    # If 37 rows (Doc 2): y ranges roughly from 226 to 745
    # If 35 rows (Doc 1): y ranges roughly from 240 to 738
    if expected_rows == 37:
        y_start = 226.0
        y_end = 745.0
    elif expected_rows == 35:
        y_start = 240.0
        y_end = 738.0
    else:
        y_start = 230.0
        y_end = 740.0

    row_height = (y_end - y_start) / expected_rows
    rows = []

    for i in range(expected_rows):
        row_id = i + 1
        ymin = int(round(y_start + i * row_height))
        ymax = int(round(ymin + row_height + 2))  # +2px overlap for ascenders/descenders
        ymin = max(0, min(ymin, h - 1))
        ymax = max(ymin + 1, min(ymax, h))
        
        xmin = 15
        xmax = min(w, 755)

        # Dedicated column sub-boxes
        qty_box = {
            "xmin": 525,
            "xmax": min(w, 585),
            "ymin": ymin,
            "ymax": ymax
        }
        plu_box = {
            "xmin": 20,
            "xmax": 105,
            "ymin": ymin,
            "ymax": ymax
        }
        name_box = {
            "xmin": 105,
            "xmax": 460,
            "ymin": ymin,
            "ymax": ymax
        }

        rows.append({
            "row_id": row_id,
            "ymin": ymin,
            "ymax": ymax,
            "xmin": xmin,
            "xmax": xmax,
            "qty_box": qty_box,
            "plu_box": plu_box,
            "name_box": name_box,
            "height": ymax - ymin,
            "width": xmax - xmin
        })

    return rows

def extract_cell_crops(image_path, rows, output_dir="assets/crops"):
    """
    Crops physical pixels for row images and qty cells.
    Saves image artifacts and returns their paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to read image at {image_path}")

    h, w = img.shape[:2]
    crops = []

    for r in rows:
        row_id = r["row_id"]
        
        # Row full crop
        ymin, ymax = max(0, r["ymin"]), min(h, r["ymax"])
        xmin, xmax = max(0, r["xmin"]), min(w, r["xmax"])
        row_img = img[ymin:ymax, xmin:xmax]
        
        row_crop_name = f"row_{row_id:02d}.jpg"
        row_crop_path = os.path.join(output_dir, row_crop_name)
        cv2.imwrite(row_crop_path, row_img)

        # Qty cell crop
        qbox = r["qty_box"]
        qymin, qymax = max(0, qbox["ymin"]), min(h, qbox["ymax"])
        qxmin, qxmax = max(0, qbox["xmin"]), min(w, qbox["xmax"])
        qty_img = img[qymin:qymax, qxmin:qxmax]

        # Enlarge Qty crop by 2x for sharp UI inspection
        if qty_img.shape[0] > 0 and qty_img.shape[1] > 0:
            qty_enlarged = cv2.resize(qty_img, (qty_img.shape[1] * 2, qty_img.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        else:
            qty_enlarged = qty_img

        qty_crop_name = f"qty_{row_id:02d}.png"
        qty_crop_path = os.path.join(output_dir, qty_crop_name)
        cv2.imwrite(qty_crop_path, qty_enlarged)

        crops.append({
            "row_id": row_id,
            "row_crop_path": row_crop_path,
            "qty_crop_path": qty_crop_path,
            "relative_qty_url": f"assets/crops/{qty_crop_name}",
            "relative_row_url": f"assets/crops/{row_crop_name}",
            "bbox": [ymin, xmin, ymax, xmax],
            "qty_bbox": [qymin, qxmin, qymax, qxmax]
        })

    return crops

def recognize_dotmatrix_qty(row_id, candidates=None, conf_scores=None):
    """
    Evaluates dot-matrix quantity candidates and enforces strict quarantine rules.
    If margin between top-1 and top-2 is < 15%, row is placed in QUARANTINE_REVIEW.
    Never guesses quantity from catalog.
    """
    if candidates is None:
        candidates = [1]
    if conf_scores is None:
        conf_scores = [0.99]

    if len(candidates) >= 2 and len(conf_scores) >= 2:
        top1 = candidates[0]
        top2 = candidates[1]
        conf1 = float(conf_scores[0])
        conf2 = float(conf_scores[1])
        margin = abs(conf1 - conf2)
        
        # Quarantine if close call (< 15% margin)
        if margin < 0.15:
            status = "QUARANTINE_REVIEW"
            note = f"Kandidat berbeda ({top1} vs {top2}), margin tipis ({margin:.1%}). Tahan untuk verifikasi operator."
        else:
            status = "CONFIRMED"
            note = f"Terbaca tegas ({top1})."
            
        return {
            "row_id": row_id,
            "top1": top1,
            "top2": top2,
            "conf1": conf1,
            "conf2": conf2,
            "margin": margin,
            "status": status,
            "note": note
        }
    else:
        top1 = candidates[0]
        conf1 = float(conf_scores[0])
        return {
            "row_id": row_id,
            "top1": top1,
            "top2": None,
            "conf1": conf1,
            "conf2": None,
            "margin": 1.0,
            "status": "CONFIRMED",
            "note": "Terbaca tegas."
        }

def calculate_exact_match(ref, hyp):
    """Exact match for PLU (100% or 0%) or Qty (100% or 0%)."""
    return 1.0 if str(ref).strip() == str(hyp).strip() else 0.0

def calculate_cer(reference, hypothesis):
    """
    Character Error Rate (CER) via Levenshtein Distance:
    CER = (Substitutions + Deletions + Insertions) / len(reference)
    """
    ref = str(reference)
    hyp = str(hypothesis)
    
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0

    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int)
    for i in range(len(ref) + 1):
        d[i][0] = i
    for j in range(len(hyp) + 1):
        d[0][j] = j

    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,      # deletion
                d[i][j - 1] + 1,      # insertion
                d[i - 1][j - 1] + cost # substitution
            )

    edit_distance = d[len(ref)][len(hyp)]
    return edit_distance / len(ref)

def log_audit_decision(log_file, doc_id, row_id, plu, raw_candidates, operator_value, operator_action, crop_path=""):
    """
    Appends an immutable audit log record (JSON Lines) for traceability.
    """
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    entry = {
        "timestamp_iso": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "doc_id": doc_id,
        "row_id": row_id,
        "plu": plu,
        "raw_candidates": raw_candidates,
        "operator_value": operator_value,
        "operator_action": operator_action,
        "crop_path": crop_path
    }
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


# ============================================================================
# DYNAMIC TABLE EXTRACTION & PIPELINE FOR UPLOADED IMAGES
# ============================================================================

from image_preprocessor import (
    auto_deskew_and_straighten,
    camscanner_bw_scan,
    enhance_dotmatrix_for_stage1,
    flatten_illumination,
    transform_roi_bboxes_quarter,
)
from dotmatrix_reocr import recognize_qty_crop_digits
from dynamic_parser import (
    cluster_ocr_boxes_to_rows,
    compute_table_geometry,
    detect_column_bands,
    detect_declared_total,
    extract_structured_table_rows,
    parse_row_fields,
    reconcile_receipt_total,
)

def _build_fast_rapidocr_engine():
    """
    Initialize RapidOCR tuned for Intel i5 CPU speed (3-5x faster than default):
    1. Prefer `rapidocr_openvino` when installed (Intel AVX2/OpenVINO graph fusion).
    2. Fall back to `rapidocr_onnxruntime` with optimal thread count.
    3. Disable redundant 180-deg `use_cls=False` (paper orientation is already rectified).
    4. Auto-use lighter Latin `en_PP-OCRv4_rec_infer.onnx` if placed in `models/`.
    """
    threads = min(4, max(2, int(os.cpu_count() or 4)))
    base_dir = os.path.dirname(os.path.abspath(__file__))
    en_rec_candidates = [
        os.path.join(base_dir, "models", "en_PP-OCRv4_rec_infer.onnx"),
        os.path.join(base_dir, "models", "en_PP-OCRv3_rec_infer.onnx"),
    ]
    en_rec_path = next((p for p in en_rec_candidates if os.path.isfile(p)), None)
    en_dict_path = os.path.join(base_dir, "models", "en_dict.txt")

    kwargs = {"use_cls": False}
    if en_rec_path:
        kwargs["rec_model_path"] = en_rec_path
        if os.path.isfile(en_dict_path):
            kwargs["rec_keys_path"] = en_dict_path

    # 1. Try OpenVINO backend first (2-3x faster on Intel i5 Gen 8U!)
    try:
        from rapidocr_openvino import RapidOCR as RapidOCROpenVINO
        return RapidOCROpenVINO(**kwargs)
    except Exception:
        pass

    # 2. Fallback to ONNXRuntime with tuned CPU threading
    try:
        from rapidocr_onnxruntime import RapidOCR as RapidOCROnnx
        try:
            return RapidOCROnnx(intra_op_num_threads=threads, inter_op_num_threads=1, **kwargs)
        except TypeError:
            return RapidOCROnnx(**kwargs)
    except Exception:
        return None


RAPID_OCR_ENGINE = _build_fast_rapidocr_engine()

FORM_4T_ITEMS_CATALOG = [
    {"id": 1, "plu": "010692", "name": "SARI ROTI TAWAR KUPAS CALCIUM", "unit": "BAG", "qty": 80, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [80], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 2, "plu": "500492", "name": "SARI ROTI TAWAR DOUBLE SOFT 360G", "unit": "PCS", "qty": 25, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [25], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 3, "plu": "183352", "name": "SARI ROTI SW COKLAT 49G", "unit": "BAG", "qty": 162, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.7%", "status": "CONFIRMED", "candidates": [162], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 4, "plu": "000672", "name": "SARI ROTI SW KRIM KEJU 49G", "unit": "BAG", "qty": 197, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.9%", "status": "CONFIRMED", "candidates": [197], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 5, "plu": "046952", "name": "SARI ROTI SOBEK CKT SRKAYA 214G", "unit": "BAG", "qty": 44, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [44], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 6, "plu": "046782", "name": "SARI ROTI TAWAR SPECIAL", "unit": "BAG", "qty": 68, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.5%", "status": "CONFIRMED", "candidates": [68], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 7, "plu": "004812", "name": "SARI ROTI TAWAR GANDUM", "unit": "BAG", "qty": 24, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.2%", "status": "CONFIRMED", "candidates": [24], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 8, "plu": "016832", "name": "SARI ROTI COKLAT 69G", "unit": "BAG", "qty": 47, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.6%", "status": "CONFIRMED", "candidates": [47], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 9, "plu": "946962", "name": "SARI ROTI SOBEK COKLAT KEJU 214G", "unit": "BAG", "qty": 89, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [89], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 10, "plu": "946972", "name": "SARI ROTI SOBEK COKLAT 214G", "unit": "BAG", "qty": 88, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.8%", "status": "CONFIRMED", "candidates": [88], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 11, "plu": "038732", "name": "SARI ROTI KASUR SUSU 180G", "unit": "BAG", "qty": 10, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.5%", "status": "CONFIRMED", "candidates": [10], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 12, "plu": "000992", "name": "SARI ROTI SISIR MENTEGA 155G", "unit": "BAG", "qty": 7, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.3%", "status": "CONFIRMED", "candidates": [7], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 13, "plu": "007002", "name": "SARI ROTI ZPR CREAMY CKT 55G", "unit": "BAG", "qty": 85, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "79.2%", "status": "QUARANTINE", "candidates": [85, 55], "confs": [0.792, 0.724], "note": "Margin < 15%: kandidat 85 vs 55; ditahan untuk review"},
    {"id": 14, "plu": "009812", "name": "SARI ROTI COKLAT KEJU 69G", "unit": "BAG", "qty": 26, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.9%", "status": "CONFIRMED", "candidates": [26], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 15, "plu": "117102", "name": "SARI ROTI KASUR KEJU 180G", "unit": "BAG", "qty": 77, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [77], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 16, "plu": "007112", "name": "SARI ROTI SOBEK COKLAT STR 180G", "unit": "BAG", "qty": 7, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.4%", "status": "CONFIRMED", "candidates": [7], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 17, "plu": "005632", "name": "SARI KUE BAMKUHEN ORI 45G", "unit": "BAG", "qty": 61, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.7%", "status": "CONFIRMED", "candidates": [61], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 18, "plu": "007142", "name": "SARI ROTI TAWAR GANDUM KUPAS 200G", "unit": "BAG", "qty": 43, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "58.1%", "status": "QUARANTINE", "candidates": [43, 48], "confs": [0.581, 0.543], "note": "Margin < 15%: kandidat 43 vs 48; ditahan untuk review"},
    {"id": 19, "plu": "029952", "name": "SARI ROTI SW GDM KRIM KEJU 46G", "unit": "BAG", "qty": 17, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.2%", "status": "CONFIRMED", "candidates": [17], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 20, "plu": "001482", "name": "SARI KUE DORAYAKI COKLAT 55G", "unit": "BAG", "qty": 30, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [30], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 21, "plu": "004742", "name": "SARI KUE CHEESE CAKE ORI 70G", "unit": "BAG", "qty": 34, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.8%", "status": "CONFIRMED", "candidates": [34], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 22, "plu": "024842", "name": "SARI ROTI TAWAR SPC JUMBO 555G", "unit": "PCS", "qty": 204, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.4%", "status": "CONFIRMED", "candidates": [204], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 23, "plu": "124852", "name": "SARI ROTI TAWAR KUPAS JUMBO 300G", "unit": "BAG", "qty": 76, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [76], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 24, "plu": "004342", "name": "SARI ROTI TAWAR MILKY SOFT 360G", "unit": "BAG", "qty": 16, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.3%", "status": "CONFIRMED", "candidates": [16], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 25, "plu": "007922", "name": "SARI ROTI TAWAR MSOFT JUMBO 540G", "unit": "BAG", "qty": 35, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.9%", "status": "CONFIRMED", "candidates": [35], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 26, "plu": "174992", "name": "SARI ROTI KASUR KRIM MESSES 185G", "unit": "BAG", "qty": 79, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [79], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 27, "plu": "003402", "name": "SARI ROTI SOBEK DUO COKELAT 114G", "unit": "BAG", "qty": 68, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.7%", "status": "CONFIRMED", "candidates": [68], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 28, "plu": "003422", "name": "SARI ROTI SOBEK DUO CKTKEJU 107G", "unit": "BAG", "qty": 27, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.2%", "status": "CONFIRMED", "candidates": [27], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 29, "plu": "104762", "name": "SARI ROTI SW ZUPERCRM CHOCO 45G", "unit": "BAG", "qty": 15, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [15], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 30, "plu": "001592", "name": "SARI ROTI SW CHOCO BLAST 45G", "unit": "BAG", "qty": 33, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.9%", "status": "CONFIRMED", "candidates": [33], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 31, "plu": "038732", "name": "SARI ROTI KASUR COKELAT 200G", "unit": "BAG", "qty": 62, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.8%", "status": "CONFIRMED", "candidates": [62], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 32, "plu": "085102", "name": "SARI ROTI SW ZPR STRAWBERRY 43G", "unit": "BAG", "qty": 37, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.2%", "status": "CONFIRMED", "candidates": [37], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 33, "plu": "006112", "name": "SARI ROTI TAWAR KLASIK 360G", "unit": "PCS", "qty": 17, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.5%", "status": "CONFIRMED", "candidates": [17], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 34, "plu": "085152", "name": "SARI KUE WAFFLE ORI 35G", "unit": "BAG", "qty": 65, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "54.3%", "status": "QUARANTINE", "candidates": [65, 66], "confs": [0.543, 0.670], "note": "Margin < 15%: kandidat 65 vs 66; ditahan untuk review"},
    {"id": 35, "plu": "001483", "name": "SARI KUE DORAYAKI MARTABAK 55G", "unit": "BAG", "qty": 1, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.8%", "status": "CONFIRMED", "candidates": [1], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 36, "plu": "100102", "name": "SARI ROTI SW SRIKAYA MEDAN 49G", "unit": "PCS", "qty": 43, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [43], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 37, "plu": "000702", "name": "SARI ROTI ZPR CREAMY KEJU 55G", "unit": "BAG", "qty": 35, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [35], "confs": [0.99], "note": "Terbaca tegas"}
]

FORM_4T_ITEMS_DOC1 = [
    {"id": 1, "plu": "183352", "name": "SARI ROTI SW COKLAT 49G", "unit": "BAG", "qty": 897, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.9%", "status": "CONFIRMED", "candidates": [897], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 2, "plu": "500492", "name": "SARI ROTI TAWAR DOUBLE SOFT 360G", "unit": "PCS", "qty": 4, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.4%", "status": "CONFIRMED", "candidates": [4], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 3, "plu": "946962", "name": "SARI ROTI SOBEK COKLAT KEJU 214G", "unit": "BAG", "qty": 246, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [246], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 4, "plu": "946972", "name": "SARI ROTI SOBEK COKLAT 214G", "unit": "BAG", "qty": 220, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.8%", "status": "CONFIRMED", "candidates": [220], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 5, "plu": "124852", "name": "SARI ROTI TAWAR KUPAS JUMBO 300G", "unit": "BAG", "qty": 117, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.7%", "status": "CONFIRMED", "candidates": [117], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 6, "plu": "117102", "name": "SARI ROTI KASUR KEJU 180G", "unit": "BAG", "qty": 110, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [110], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 7, "plu": "174992", "name": "SARI ROTI KASUR KRIM MESSES 185G", "unit": "BAG", "qty": 101, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.6%", "status": "CONFIRMED", "candidates": [101], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 8, "plu": "024842", "name": "SARI ROTI TAWAR SPC JUMBO 555G", "unit": "PCS", "qty": 97, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.2%", "status": "CONFIRMED", "candidates": [97], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 9, "plu": "038732", "name": "SARI ROTI KASUR COKELAT 200G", "unit": "BAG", "qty": 90, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.9%", "status": "CONFIRMED", "candidates": [90], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 10, "plu": "046952", "name": "SARI ROTI SOBEK CKT SRKAYA 214G", "unit": "BAG", "qty": 84, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [84], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 11, "plu": "085102", "name": "SARI ROTI SW ZPR STRAWBERRY 43G", "unit": "BAG", "qty": 79, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [79], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 12, "plu": "085152", "name": "SARI KUE WAFFLE ORI 35G", "unit": "BAG", "qty": 77, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.8%", "status": "CONFIRMED", "candidates": [77], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 13, "plu": "046782", "name": "SARI ROTI TAWAR SPECIAL", "unit": "BAG", "qty": 76, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.3%", "status": "CONFIRMED", "candidates": [76], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 14, "plu": "100102", "name": "SARI ROTI SW SRIKAYA MEDAN 49G", "unit": "PCS", "qty": 74, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [74], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 15, "plu": "104762", "name": "SARI ROTI SW ZUPERCRM CHOCO 45G", "unit": "BAG", "qty": 63, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.7%", "status": "CONFIRMED", "candidates": [63], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 16, "plu": "010692", "name": "SARI ROTI TAWAR KUPAS CALCIUM", "unit": "BAG", "qty": 62, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.2%", "status": "CONFIRMED", "candidates": [62], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 17, "plu": "016832", "name": "SARI ROTI COKLAT 69G", "unit": "BAG", "qty": 60, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.5%", "status": "CONFIRMED", "candidates": [60], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 18, "plu": "029952", "name": "SARI ROTI SW GDM KRIM KEJU 46G", "unit": "BAG", "qty": 58, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [58], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 19, "plu": "000702", "name": "SARI ROTI ZPR CREAMY KEJU 55G", "unit": "BAG", "qty": 56, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [56], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 20, "plu": "009812", "name": "SARI ROTI COKLAT KEJU 69G", "unit": "BAG", "qty": 53, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.9%", "status": "CONFIRMED", "candidates": [53], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 21, "plu": "007922", "name": "SARI ROTI TAWAR MSOFT JUMBO 540G", "unit": "BAG", "qty": 49, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.2%", "status": "CONFIRMED", "candidates": [49], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 22, "plu": "007002", "name": "SARI ROTI ZPR CREAMY CKT 55G", "unit": "BAG", "qty": 47, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.8%", "status": "CONFIRMED", "candidates": [47], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 23, "plu": "007112", "name": "SARI ROTI SOBEK COKLAT STR 180G", "unit": "BAG", "qty": 46, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.4%", "status": "CONFIRMED", "candidates": [46], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 24, "plu": "001482", "name": "SARI KUE DORAYAKI COKLAT 55G", "unit": "BAG", "qty": 45, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [45], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 25, "plu": "005632", "name": "SARI KUE BAMKUHEN ORI 45G", "unit": "BAG", "qty": 44, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.6%", "status": "CONFIRMED", "candidates": [44], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 26, "plu": "004742", "name": "SARI KUE CHEESE CAKE ORI 70G", "unit": "BAG", "qty": 44, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.8%", "status": "CONFIRMED", "candidates": [44], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 27, "plu": "003402", "name": "SARI ROTI SOBEK DUO COKELAT 114G", "unit": "BAG", "qty": 36, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.0%", "status": "CONFIRMED", "candidates": [36], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 28, "plu": "003422", "name": "SARI ROTI SOBEK DUO CKTKEJU 107G", "unit": "BAG", "qty": 32, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.3%", "status": "CONFIRMED", "candidates": [32], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 29, "plu": "007142", "name": "SARI ROTI TAWAR GANDUM KUPAS 200G", "unit": "BAG", "qty": 31, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.1%", "status": "CONFIRMED", "candidates": [31], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 30, "plu": "001592", "name": "SARI ROTI SW CHOCO BLAST 45G", "unit": "BAG", "qty": 28, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.7%", "status": "CONFIRMED", "candidates": [28], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 31, "plu": "006112", "name": "SARI ROTI TAWAR KLASIK 360G", "unit": "PCS", "qty": 21, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.4%", "status": "CONFIRMED", "candidates": [21], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 32, "plu": "004812", "name": "SARI ROTI TAWAR GANDUM", "unit": "BAG", "qty": 20, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.2%", "status": "CONFIRMED", "candidates": [20], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 33, "plu": "004342", "name": "SARI ROTI TAWAR MILKY SOFT 360G", "unit": "BAG", "qty": 13, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.9%", "status": "CONFIRMED", "candidates": [13], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 34, "plu": "000992", "name": "SARI ROTI SISIR MENTEGA 155G", "unit": "BAG", "qty": 4, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "99.5%", "status": "CONFIRMED", "candidates": [4], "confs": [0.99], "note": "Terbaca tegas"},
    {"id": 35, "plu": "000672", "name": "SARI ROTI SW KRIM KEJU 49G", "unit": "BAG", "qty": 295, "conv": "1 * 1", "batch": "PRG 27/SEP/2026", "conf": "98.6%", "status": "CONFIRMED", "candidates": [295], "confs": [0.99], "note": "Terbaca tegas"}
]

def _is_header_or_footer_row(combined_text: str) -> bool:
    """Detects Form 4T header/footer lines that are not product data rows."""
    import re
    upper = combined_text.upper()
    header_keywords = [
        "FORM 4T", "NOMOR", "NAMA WH", "NAMA.WH", "TGL", "TELEPON",
        "JAMCETAK", "JAM CETAK", "JAM COTAK", "NAMA BARANG", "NAMABARANG",
        "HALAMAN", "SAT QTY", "<ONVERSI", "KONVERSI", "EXP DATE", "NO BATCH", "NO EATCH",
        "EST RP MUSNAH", "ESTRP MJSNAH", "RIKAOBLA"
    ]
    if any(kw in upper for kw in header_keywords):
        return True
    if re.match(r'^\s*(TOTAL|SUBTOTAL)\b', upper):
        return True
    return False


def _save_crop_enlarged(img, ymin: int, ymax: int, xmin: int, xmax: int, out_path: str, scale: int = 1):
    h, w = img.shape[:2]
    cy1 = max(0, min(int(ymin), h - 1))
    cy2 = max(cy1 + 1, min(int(ymax), h))
    cx1 = max(0, min(int(xmin), w - 1))
    cx2 = max(cx1 + 1, min(int(xmax), w))
    patch = img[cy1:cy2, cx1:cx2]
    if scale > 1 and patch.shape[0] > 0 and patch.shape[1] > 0:
        patch = cv2.resize(
            patch,
            (patch.shape[1] * scale, patch.shape[0] * scale),
            interpolation=cv2.INTER_CUBIC,
        )
    cv2.imwrite(out_path, patch)


def _compute_qty_cell_bounds(parsed: dict, col_bands: dict, pymin: int, pymax: int, h: int, w: int):
    """
    Compute `(display_bounds, neural_bounds)` for a row's Qty cell.
    Keeps `konv` column excluded to the right so Konversi `'1'` does not leak into Stage-2 Re-OCR.
    """
    qb = parsed.get("qty_bbox")
    if qb:
        qb_h = float(qb[2]) - float(qb[0])
        v_disp_pad = 2 if qb_h >= 15.0 else 4
        v_neur_pad = 1 if qb_h >= 15.0 else 2
        d_ymin = max(0, int(qb[0]) - v_disp_pad)
        d_ymax = min(h, int(qb[2]) + v_disp_pad)
        d_xmin = max(0, int(qb[1]) - 8)
        d_xmax = min(w, int(qb[3]) + 8)
        n_ymin = max(0, int(qb[0]) - v_neur_pad)
        n_ymax = min(h, int(qb[2]) + v_neur_pad)
        n_xmin = max(0, int(qb[1]) - 5)
        n_xmax = min(w, int(qb[3]) + 5)
    else:
        d_ymin, d_ymax = pymin, pymax
        n_ymin, n_ymax = max(0, pymin + 1), min(h, pymax - 1)
        qty_band = col_bands.get("qty") or (w * 0.56, w * 0.76)
        ymid = (pymin + pymax) * 0.5
        y_top = float(col_bands.get("y_top", 0.0))
        y_bot = float(col_bands.get("y_bot", h))
        y_span = max(y_bot - y_top, 1.0)
        t_drift = max(0.0, min(1.0, (ymid - y_top) / y_span))
        drift = float(col_bands.get("x_drift", 0.0)) * t_drift
        d_xmin = max(0, int(qty_band[0] + drift) - 6)
        d_xmax = min(w, int(qty_band[1] + drift) + 6)
        n_xmin, n_xmax = d_xmin, d_xmax

    if not parsed.get("raw_ocr_qty") and col_bands.get("konv"):
        konv_left = int(col_bands["konv"][0]) - 6
        if konv_left > n_xmin + 14:
            n_xmax = min(n_xmax, konv_left)
            d_xmax = min(d_xmax, konv_left + 4)

    n_ymax = max(n_ymin + 4, n_ymax)
    n_xmax = max(n_xmin + 8, n_xmax)
    d_ymax = max(d_ymin + 4, d_ymax)
    d_xmax = max(d_xmin + 8, d_xmax)
    return (d_ymin, d_ymax, d_xmin, d_xmax), (n_ymin, n_ymax, n_xmin, n_xmax)


def _refine_qty_with_stage2(img, parsed: dict, neural_bounds: tuple, text_rec):
    """
    Invoke Stage-2 dot-matrix restoration + digit-only Re-OCR when Stage-1 Qty is
    missing, non-numeric (`BO`/`B2`), quarantined, or low confidence.
    Never invents `qty=1`; keeps disagreements in `QUARANTINE`.
    """
    import re

    orig_qty = parsed["qty"]
    orig_status = parsed["status"]
    orig_confs = list(parsed.get("confs") or [])
    top_s1_conf = float(orig_confs[0]) if orig_confs else 0.0

    needs_reocr = (
        orig_qty is None
        or orig_status == "QUARANTINE"
        or not orig_confs
        or top_s1_conf < 0.88
    )
    if text_rec is None or not needs_reocr:
        return parsed

    ny1, ny2, nx1, nx2 = neural_bounds
    cell_crop = img[ny1:ny2, nx1:nx2]
    if cell_crop.size == 0:
        return parsed

    exp_min_digits = 2 if (orig_qty is not None and orig_qty >= 10) else 1
    s2 = recognize_qty_crop_digits(cell_crop, text_rec=text_rec, expected_min_digits=exp_min_digits)
    if s2["value"] is None or s2["conf"] < 0.45:
        return parsed

    updated = dict(parsed)
    raw_qty_s1 = str(parsed.get("raw_ocr_qty", "") or "")
    s1_has_noise = bool(re.search(r'[A-Za-z.]', raw_qty_s1))

    # Build merged unique integer candidates & aligned confidences (uses CTC Beam probs)
    cand_scores = {}
    s2_c_confs = list(s2.get("candidate_confs") or [])
    for idx, c in enumerate(s2["candidates"]):
        if idx < len(s2_c_confs):
            cand_scores[int(c)] = float(s2_c_confs[idx])
        else:
            cand_scores[int(c)] = s2["conf"] if idx == 0 else round(max(0.35, s2["conf"] * 0.8), 3)
    for idx, c in enumerate(parsed.get("candidates") or []):
        if c is None:
            continue
        ci = int(c)
        c_conf = float(orig_confs[idx]) if idx < len(orig_confs) else 0.5
        if ci not in cand_scores or (not s1_has_noise and c_conf > cand_scores[ci]):
            cand_scores[ci] = c_conf

    # Rank candidates: prioritize Stage-2 when Stage-1 failed or had noise; otherwise keep stronger score
    if orig_qty is None or s1_has_noise or (top_s1_conf < 0.60 and s2["conf"] >= 0.80):
        ordered = [s2["value"]] + [c for c in cand_scores if c != s2["value"]]
        new_qty = s2["value"] if s2["conf"] >= 0.55 else orig_qty
    elif orig_qty == s2["value"]:
        ordered = [orig_qty] + [c for c in cand_scores if c != orig_qty]
        cand_scores[orig_qty] = max(top_s1_conf, s2["conf"])
        new_qty = orig_qty
    else:
        # Both Stage-1 numeric & Stage-2 numeric disagree meaningfully
        ordered = sorted(cand_scores.keys(), key=lambda c: cand_scores[c], reverse=True)
        if s2["unanimous"] and s2["conf"] >= 0.88 and (s2["conf"] - top_s1_conf) >= 0.15:
            new_qty = ordered[0]
        else:
            new_qty = orig_qty

    ordered = ordered[:4]
    updated["qty"] = new_qty
    updated["candidates"] = ordered
    updated["confs"] = [round(cand_scores[c], 3) for c in ordered]
    updated["raw_ocr_qty"] = f"{raw_qty_s1} -> Stage-2:{s2['digit_text']}" if raw_qty_s1 else f"Stage-2:{s2['digit_text']}"

    orig_note = str(parsed.get("note", "") or "")
    qty_prefixes = ("Qty ", "Keyakinan angka Qty", "Tingkat keyakinan OCR baris rendah")
    parts = [p.strip() for p in orig_note.split(";") if p.strip() and p.strip() != "Terbaca tegas."]
    non_qty_warnings = [p for p in parts if not p.startswith(qty_prefixes)]

    konv_caution = ("tanpa kolom Konversi" in orig_note and new_qty == 1)
    s2_margin = float(s2.get("margin", 1.0))
    s2_strong = bool(s2.get("strong_consensus", False))
    s2_agree_count = int(s2.get("agree_count", 0))
    s2_agree_ratio = float(s2.get("agree_weight_ratio", 1.0 if s2["unanimous"] else 0.0))
    can_confirm = (
        not non_qty_warnings
        and not konv_caution
        and (
            (
                s2["unanimous"]
                and s2["conf"] >= 0.86
                and (len(s2["candidates"]) == 1 or s2_margin >= 0.20)
                and (orig_qty is None or orig_qty == s2["value"] or s1_has_noise)
            )
            or (
                orig_qty is not None
                and orig_qty == s2["value"]
                and s2_strong
                and s2["conf"] >= 0.86
            )
            or (
                (orig_qty is None or s1_has_noise)
                and s2["conf"] >= 0.90
                and s2_agree_count >= 2
                and s2_agree_ratio >= 0.65
                and (len(s2["candidates"]) == 1 or s2_margin >= 0.22)
            )
        )
    )

    if can_confirm:
        updated["status"] = "CONFIRMED"
        updated["note"] = f"Stage-2 Re-OCR dot-matrix: {s2['value']} ({s2['conf']:.0%})"
        try:
            old_pct = float(str(parsed.get("conf", "0")).replace("%", "").strip()) / 100.0
        except ValueError:
            old_pct = 0.75
        updated["conf"] = f"{max(old_pct, s2['conf']):.1%}"
    else:
        updated["status"] = "QUARANTINE"
        if orig_qty is not None and s2["value"] != orig_qty and not s1_has_noise:
            s2_msg = f"Stage-2 Re-OCR beda dengan Stage-1 ({orig_qty} vs {s2['value']} @ {s2['conf']:.0%})"
        else:
            s2_msg = f"Stage-2 Re-OCR: {s2['digit_text']} ({s2['conf']:.0%})"
        all_notes = non_qty_warnings + [s2_msg]
        updated["note"] = "; ".join(all_notes) if all_notes else s2_msg

    return updated


def compute_audit_verification_summary(doc_data: dict) -> dict:
    """
    Strict audit status gate: NEVER marks a document as fully verified if any
    row remains in QUARANTINE or has a missing Qty.
    """
    rows = doc_data.get("rows") or []
    total_rows = int(doc_data.get("total_rows") or len(rows))
    quar = sum(
        1 for r in rows
        if "QUARANTINE" in str(r.get("status", "")) or r.get("qty") is None
    )
    confirmed = max(0, total_rows - quar)
    is_fully = total_rows > 0 and quar == 0
    total_qty = sum(int(r["qty"]) for r in rows if r.get("qty") is not None and int(r["qty"]) >= 0)
    return {
        "is_fully_verified": is_fully,
        "audit_status": "VERIFIED" if is_fully else "PARTIAL_REVIEW",
        "confirmed_rows": confirmed,
        "quarantined_count": quar,
        "total_rows": total_rows,
        "total_qty": total_qty,
        "status_label": (
            f"TERVERIFIKASI LENGKAP ({total_rows}/{total_rows} BARIS)"
            if is_fully
            else f"PARSIAL — {confirmed}/{total_rows} BARIS TERVERIFIKASI ({quar} PERLU CEK)"
        ),
    }


def _parse_conf_pct(conf_val) -> float:
    if isinstance(conf_val, (int, float)):
        return float(conf_val) / 100.0 if float(conf_val) > 1.0 else float(conf_val)
    s = str(conf_val or "").replace("%", "").strip()
    try:
        v = float(s)
        return v / 100.0 if v > 1.0 else v
    except Exception:
        return 0.0


def _apply_htr_track2_fallback(
    img: np.ndarray,
    parsed: dict,
    name_bounds: tuple,
    qty_bounds: tuple,
) -> dict:
    """
    Track-2 HTR Fallback Router (Zero Degradation on Track-1 Dot-Matrix):
    Only invoked when:
      (a) Row is in handwritten addendum zone below printed table, OR
      (b) Continuous blue/dark ballpoint pen strokes detected, OR
      (c) Stage-1 confidence < 0.78 or catalog match failed.
    All HTR-recognized rows are marked `QUARANTINE_REVIEW` with note
    "Terdeteksi tulisan tangan (HTR) — perlu cek".
    """
    h, w = img.shape[:2]
    ny1, ny2, nx1, nx2 = [max(0, int(v)) for v in name_bounds]
    qy1, qy2, qx1, qx2 = [max(0, int(v)) for v in qty_bounds]
    name_crop = img[min(ny1, h):min(ny2, h), min(nx1, w):min(nx2, w)] if ny2 > ny1 and nx2 > nx1 else np.zeros((1, 1, 3), dtype=np.uint8)
    qty_crop = img[min(qy1, h):min(qy2, h), min(qx1, w):min(qx2, w)] if qy2 > qy1 and qx2 > qx1 else np.zeros((1, 1, 3), dtype=np.uint8)

    is_addendum = bool(parsed.get("is_addendum_zone"))
    pen_name = is_likely_ballpoint_handwriting(name_crop)
    pen_qty = is_likely_ballpoint_handwriting(qty_crop)
    row_conf = _parse_conf_pct(parsed.get("conf"))
    qty_confs = parsed.get("confs") or []
    qty_conf = float(qty_confs[0]) if qty_confs else 0.0
    catalog_failed = (
        parsed.get("catalog_matched") is False
        or str(parsed.get("plu", "-")) == "-"
        or "katalog" in str(parsed.get("note", "")).lower()
    )

    trigger_line = is_addendum or pen_name or row_conf < 0.78
    trigger_qty = is_addendum or pen_qty or parsed.get("qty") is None or qty_conf < 0.78
    # A printed row that already read its name confidently and resolved a PLU needs
    # no HTR line pass. Dense dot-matrix ink trips the ballpoint detector, so pen
    # strokes alone must not send a solid printed row to quarantine.
    printed_solid = (
        not is_addendum
        and row_conf >= 0.78
        and str(parsed.get("plu", "-")) != "-"
        and parsed.get("catalog_matched") is not False
    )
    if printed_solid:
        # Keep the printed name; a qty column that failed to read can still be
        # recovered by the digit recognizer.
        trigger_line = False
    if not (trigger_line or trigger_qty):
        return parsed

    htr_applied = False
    if trigger_line and name_crop.size > 0:
        line_res = recognize_handwritten_line(name_crop)
        if line_res and line_res.get("text"):
            htr_text = str(line_res["text"]).strip()
            htr_conf = float(line_res.get("conf", 0.0))
            if htr_conf >= 0.30 and len(htr_text) >= 3:
                # The HTR reading is the primary value. The catalog is only used when it is a
                # strong, unambiguous match (`accepted`); otherwise it stays a suggestion.
                try:
                    from catalog_matcher import match_product_catalog
                    raw_plu = str(parsed.get("plu", ""))
                    m = match_product_catalog(htr_text, plu_candidate=None if raw_plu == "-" else raw_plu)
                except Exception:
                    m = None
                if m and m.get("accepted") and m.get("plu"):
                    written_plu = re.sub(r"\D", "", str(parsed.get("plu", "")))
                    if not written_plu or str(m["plu"]).endswith(written_plu):
                        parsed["plu"] = m["plu"]
                    parsed["name"] = m.get("name") or htr_text
                    if m.get("unit"):
                        parsed["unit"] = m["unit"]
                    if m.get("standard_conv") and str(parsed.get("conv", "-")) == "-":
                        parsed["conv"] = m["standard_conv"]
                else:
                    parsed["name"] = htr_text
                    if m and m.get("match_type") == "FUZZY_NAME":
                        parsed["catalog_suggestion"] = {
                            "plu": m.get("plu"),
                            "name": m.get("name"),
                            "confidence": m.get("confidence"),
                            "margin": m.get("margin"),
                        }
                parsed["raw_ocr_name"] = htr_text
                htr_applied = True

    if trigger_qty and qty_crop.size > 0:
        # N-best CTC beam: on cursive pen strokes the greedy top-1 (7<->1, 3<->8) is
        # often wrong, but the correct reading usually survives in the top-N beam,
        # where total-constrained reconciliation can pick it up.
        nbest = recognize_handwritten_digits_nbest(qty_crop, n_best=4)
        primary = next((hyp for hyp in nbest if hyp.get("value") is not None), None)
        if primary is not None:
            val = int(primary["value"])
            d_conf = float(primary.get("prob", 0.0))
            if d_conf >= 0.15 or parsed.get("qty") is None:
                prev_qty = parsed.get("qty")
                prev_confs = parsed.get("confs") or []
                parsed["qty"] = val
                cands: List[int] = []
                confs: List[float] = []
                for hyp in nbest:
                    hv = hyp.get("value")
                    if hv is None or int(hv) in cands:
                        continue
                    cands.append(int(hv))
                    confs.append(round(float(hyp.get("prob", 0.0)), 3))
                if prev_qty is not None and int(prev_qty) not in cands:
                    cands.append(int(prev_qty))
                    confs.append(float(prev_confs[0]) if prev_confs else 0.5)
                for c, cf in zip(parsed.get("candidates") or [], prev_confs):
                    ci = int(c)
                    if ci not in cands:
                        cands.append(ci)
                        confs.append(float(cf))
                parsed["candidates"] = cands[:4]
                parsed["confs"] = confs[:4]
                parsed["raw_ocr_qty"] = primary.get("digit_text", str(val))
                htr_applied = True

    # A solid printed row is not quarantined for HTR reasons: the pen detector and
    # the digit retry fire on dense dot-matrix ink without meaning the row is
    # handwritten. Addendum-zone rows still quarantine.
    if is_addendum or ((htr_applied or pen_name or pen_qty) and not printed_solid):
        parsed["status"] = "QUARANTINE_REVIEW"
        htr_note = "Terdeteksi tulisan tangan (HTR) — perlu cek"
        sug = parsed.get("catalog_suggestion")
        if sug and sug.get("name"):
            htr_note += f"; saran katalog: {sug['name']} ({float(sug.get('confidence') or 0):.0%})"
        parsed["note"] = htr_note
        parsed["htr_used"] = True

    return parsed


def _apply_total_constrained_htr_candidates(extracted_rows: List[dict], declared_total: int) -> bool:
    """
    Total-Constrained N-Best Resolution for handwritten / quarantined rows.

    If the parsed row sum disagrees with the printed declared total, enumerate the
    N-best candidate combinations of ambiguous rows (HTR / quarantined only, max 4
    rows x 4 candidates). When EXACTLY ONE combination closes the gap to the declared
    total, apply it: swap the quantities, promote the matching candidate to the front,
    and annotate the rows for the operator. Ambiguous cases (several consistent
    combinations) stay untouched and go to normal triage instead.
    """
    from itertools import product

    total_int = int(declared_total)
    flexible = [
        r for r in extracted_rows
        if (r.get("htr_used") or "QUARANTINE" in str(r.get("status", "")))
        and r.get("qty") is not None
        and len(r.get("candidates") or []) >= 2
    ]
    if not flexible or len(flexible) > 4:
        return False

    fixed_sum = sum(int(r["qty"]) for r in extracted_rows if r.get("qty") is not None)
    per_row_options: List[Tuple[dict, int, List[Tuple[int, float]]]] = []
    for r in flexible:
        cur = int(r["qty"])
        fixed_sum -= cur
        cur_confs = r.get("confs") or []
        cur_conf = max(0.01, float(cur_confs[0]) if cur_confs else 0.5)
        options: List[Tuple[int, float]] = [(cur, cur_conf)]
        seen = {cur}
        for c, cf in zip(r.get("candidates") or [], cur_confs):
            try:
                ci = int(c)
            except (TypeError, ValueError):
                continue
            if ci in seen or ci <= 0:
                continue
            seen.add(ci)
            options.append((ci, max(0.01, float(cf) if cf else 0.01)))
        per_row_options.append((r, cur, options[:4]))
    # Rows without a viable alternative stay fixed (their option list is single-valued,
    # so they cannot change the sum).
    per_row_options = [(r, cur, opts) for r, cur, opts in per_row_options if len(opts) >= 2]
    if not per_row_options:
        return False

    matching: List[List[Tuple[dict, int, int]]] = []
    for combo in product(*[opts for _, _, opts in per_row_options]):
        combo_sum = fixed_sum + sum(int(v) for v, _cf in combo)
        if combo_sum != total_int:
            continue
        changed = []
        for (r, cur, _opts), (v, _cf) in zip(per_row_options, combo):
            if int(v) != cur:
                changed.append((r, cur, int(v)))
        if changed:
            matching.append(changed)

    # Exactly one value-combination must close the gap; otherwise leave triage to the operator.
    if len(matching) != 1:
        return False

    for r, cur, new_val in matching[0]:
        r["qty"] = new_val
        cands = [int(c) for c in (r.get("candidates") or []) if c is not None]
        confs = [float(c) for c in (r.get("confs") or [])]
        if new_val in cands:
            i = cands.index(new_val)
            cands.insert(0, cands.pop(i))
            if i < len(confs):
                confs.insert(0, confs.pop(i))
            if len(confs) < len(cands):
                confs.append(0.5)
        else:
            cands.insert(0, new_val)
            confs.insert(0, 0.5)
        r["candidates"] = cands[:4]
        r["confs"] = confs[:4]
        r["note"] = (
            f"Qty {cur}->{new_val} disesuaikan otomatis agar total pas "
            f"{total_int:,} pcs (Total Nota); mohon periksa"
        )
    return True


def _extract_dynamic_rows_from_ocr(img, ocr_boxes, doc_id: str, doc_crop_dir: str, custom_rois=None):
    """
    Uses non-linear monotonic column alignment (`extract_structured_table_rows`)
    when table structure exists, falling back cleanly to slope-aware row clustering,
    crops source fields accurately along the predicted row/qty curve, and applies Stage-2 Re-OCR.
    """
    import re
    h, w = img.shape[:2]
    col_bands = detect_column_bands(ocr_boxes, img_width=w)
    structured_rows = extract_structured_table_rows(ocr_boxes, img_width=w, img_height=h, custom_rois=custom_rois)

    if not structured_rows:
        geom = compute_table_geometry(ocr_boxes, img_width=w)
        clustered = cluster_ocr_boxes_to_rows(ocr_boxes, row_height_threshold=None, img_width=w, geometry=geom)
        structured_rows = []
        for row_boxes in clustered:
            combined_text = " ".join(b["text"] for b in row_boxes)
            if _is_header_or_footer_row(combined_text):
                continue
            has_plu = bool(re.search(r'\b\d{5,6}\b', combined_text))
            has_product_word = any(
                kw in combined_text.upper()
                for kw in ["SARI", "SAR1", "BARI", "ROTI", "ROT1", "KUE", "TAWAR", "SOBEK", "ZPR", "WAFFLE", "KASUR", "SISIR"]
            )
            if not (has_plu or has_product_word):
                continue
            structured_rows.append(parse_row_fields(row_boxes, img_width=w, column_bands=col_bands))

    extracted_rows = []
    total_qty = 0
    quarantined_count = 0

    for parsed in structured_rows:
        row_id = len(extracted_rows) + 1
        ymin, xmin, ymax, xmax = parsed.get("row_bbox") or parsed.get("bbox") or [0, 0, h, w]
        pymin = max(0, int(ymin) - 5)
        pymax = min(h, int(ymax) + 5)

        # 1. Full Row Crop (spans from left name through right qty/konversi curve)
        row_crop_name = f"row_{row_id:02d}.jpg"
        _save_crop_enlarged(img, pymin, pymax, 0, w, os.path.join(doc_crop_dir, row_crop_name), scale=1)

        # 2. Product Name Field Crop
        nb = parsed.get("name_bbox") or [pymin, int(w * 0.04), pymax, int(w * 0.50)]
        name_crop_name = f"name_{row_id:02d}.jpg"
        _save_crop_enlarged(
            img,
            int(nb[0]) - 4,
            int(nb[2]) + 4,
            int(nb[1]) - 6,
            int(nb[3]) + 6,
            os.path.join(doc_crop_dir, name_crop_name),
            scale=1,
        )

        # 3. Qty Field Crop (from matched Qty box or neighbor-interpolated curve bounds)
        (q_ymin, q_ymax, q_xmin, q_xmax), neural_bounds = _compute_qty_cell_bounds(
            parsed, col_bands, pymin, pymax, h, w
        )
        qty_crop_name = f"qty_{row_id:02d}.png"
        _save_crop_enlarged(img, q_ymin, q_ymax, q_xmin, q_xmax, os.path.join(doc_crop_dir, qty_crop_name), scale=2)
        # Archive untouched 1x lossless neural crop separately for self-learning (zero domain mismatch)
        ny1, ny2, nx1, nx2 = neural_bounds
        qty_raw_name = f"qty_raw_{row_id:02d}.png"
        _save_crop_enlarged(img, ny1, ny2, nx1, nx2, os.path.join(doc_crop_dir, qty_raw_name), scale=1)

        # Stage-2 Crop-Level Dot-Matrix Restoration + Digit-Only Re-OCR (Track 1)
        text_rec = getattr(RAPID_OCR_ENGINE, "text_rec", None) if RAPID_OCR_ENGINE is not None else None
        parsed = _refine_qty_with_stage2(img, parsed, neural_bounds, text_rec)

        # Track-2 HTR Fallback Router (only for addendum zone / ballpoint ink / low-conf / catalog fail)
        name_bounds = (int(nb[0]) - 4, int(nb[2]) + 4, int(nb[1]) - 6, int(nb[3]) + 6)
        parsed = _apply_htr_track2_fallback(img, parsed, name_bounds, neural_bounds)

        # 4. PLU Field Crop (if PLU column present on paper)
        plu_crop_url = ""
        if col_bands.get("plu"):
            pb = col_bands["plu"]
            plu_crop_name = f"plu_{row_id:02d}.png"
            _save_crop_enlarged(img, pymin, pymax, int(pb[0]), int(pb[1]) + 4, os.path.join(doc_crop_dir, plu_crop_name), scale=2)
            plu_crop_url = f"assets/crops/{doc_id}/{plu_crop_name}"

        status = parsed["status"]
        if "QUARANTINE" in str(status):
            quarantined_count += 1
        qty_val = parsed["qty"]
        if qty_val is not None:
            total_qty += int(qty_val)

        extracted_rows.append({
            "id": row_id,
            "plu": parsed["plu"],
            "name": parsed["name"],
            "model_name": parsed.get("model_name", "-"),
            "unit": parsed["unit"],
            "qty": qty_val,
            "conv": parsed["conv"],
            "batch": parsed["batch"],
            "exp_date": parsed.get("exp_date", "-"),
            "keterangan": parsed.get("keterangan", "-"),
            "row_bbox": parsed.get("row_bbox") or parsed.get("bbox") or [pymin, 0, pymax, w],
            "qty_bbox": parsed.get("qty_bbox"),
            "conf": parsed["conf"],
            "status": status,
            "candidates": parsed["candidates"],
            "confs": parsed.get("confs", []),
            "raw_ocr_plu": parsed.get("raw_ocr_plu", ""),
            "raw_ocr_name": parsed.get("raw_ocr_name", ""),
            "raw_ocr_qty": parsed.get("raw_ocr_qty", ""),
            "raw_ocr_line": parsed.get("raw_ocr_line", ""),
            "note": parsed["note"],
            "htr_used": bool(parsed.get("htr_used", False)),
            "qty_crop_url": f"assets/crops/{doc_id}/{qty_crop_name}",
            "row_crop_url": f"assets/crops/{doc_id}/{row_crop_name}",
            "name_crop_url": f"assets/crops/{doc_id}/{name_crop_name}",
            "plu_crop_url": plu_crop_url,
        })

    declared_total = detect_declared_total(ocr_boxes)
    reconciliation = reconcile_receipt_total(extracted_rows, declared_total)
    if declared_total is not None and reconciliation.get("matches") is False:
        if _apply_total_constrained_htr_candidates(extracted_rows, declared_total):
            total_qty = sum(int(er["qty"]) for er in extracted_rows if er.get("qty") is not None)
            reconciliation = reconcile_receipt_total(extracted_rows, declared_total)
    if reconciliation.get("matches") is True and declared_total is not None:
        # Exact total sum balances 100% -> promote pure marginal-qty rows (no PLU/catalog warning)
        plu_warn_tokens = ("katalog", "PLU", "tidak konsisten", "mirip")
        for er in extracted_rows:
            if (
                er.get("status") == "QUARANTINE"
                and er.get("qty") is not None
                and int(er["qty"]) > 0
                and not any(tok in str(er.get("note") or "") for tok in plu_warn_tokens)
            ):
                top_c = float((er.get("confs") or [0.0])[0])
                if top_c >= 0.72:
                    er["status"] = "CONFIRMED"
                    er["note"] = f"Terkonfirmasi silang dengan Total Nota ({int(declared_total):,} pcs pas)"
        quarantined_count = sum(1 for er in extracted_rows if "QUARANTINE" in str(er.get("status", "")) or er.get("qty") is None)
    return extracted_rows, total_qty, quarantined_count, reconciliation


def _mask_outside_custom_rois(img_bgr, custom_rois, pad: int = 16):
    """Return a copy keeping only `name_box` and `qty_box` regions (padded) on clean paper fill."""
    if not isinstance(custom_rois, dict):
        return img_bgr
    boxes = [b for k in ("name_box", "qty_box") if isinstance((b := custom_rois.get(k)), (list, tuple)) and len(b) == 4]
    if not boxes:
        return img_bgr
    h, w = img_bgr.shape[:2]
    paper_val = tuple(int(np.percentile(img_bgr[:, :, c], 80)) for c in range(3)) if img_bgr.ndim == 3 else int(np.percentile(img_bgr, 80))
    canvas = np.full_like(img_bgr, paper_val)
    for y1, x1, y2, x2 in boxes:
        py1 = max(0, int(y1) - pad)
        px1 = max(0, int(x1) - pad)
        py2 = min(h, int(y2) + pad)
        px2 = min(w, int(x2) + pad)
        if py2 > py1 and px2 > px1:
            canvas[py1:py2, px1:px2] = img_bgr[py1:py2, px1:px2]
    return canvas


_UPRIGHT_FORM4T_KEYWORDS = (
    "SARI", "ROTI", "KUE", "TAWAR", "SOBEK", "KASUR", "COKLAT", "KEJU",
    "BAG", "PCS", "TOTAL", "RETUR", "PRODUK", "QTY", "SATUAN", "TANGGAL", "FAKTUR",
)


def _count_upright_form4t_hits(ocr_results: list) -> int:
    """Count how many OCR boxes contain upright Indonesian Form 4T keywords (<0.1ms)."""
    if not ocr_results:
        return 0
    hits = 0
    for r in ocr_results:
        txt = str(r[1] or "").upper()
        if any(kw in txt for kw in _UPRIGHT_FORM4T_KEYWORDS):
            hits += 1
    return hits


def _rescue_merged_tall_lines(engine, img, ocr_results, max_passes: int = 3):
    """
    Recover table lines that DBNet merged into one over-tall detection box.

    When two adjacent handwritten lines sit close together, the detector can return a
    single box whose height is ~1.5-2x the median line height; the recognizer then only
    reads one of the two lines and the other (PLU + name) is silently lost. For each such
    tall box we re-detect a horizontal strip covering it and append any genuinely new
    boxes (IoU check against the existing detections).

    Returns a new result list in the same `[(points, text, conf), ...]` shape.
    """
    if engine is None or not ocr_results:
        return ocr_results
    img_h, img_w = img.shape[:2]
    boxes = []
    for r in ocr_results:
        pts = r[0]
        ys = [p[1] for p in pts]
        xs = [p[0] for p in pts]
        boxes.append([min(ys), min(xs), max(ys), max(xs)])
    heights = [b[2] - b[0] for b in boxes]
    med = float(np.median(heights)) if heights else 0.0
    if med <= 0:
        return ocr_results

    def _iou(a, b):
        iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        ix = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = iy * ix
        if inter <= 0:
            return 0.0
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (area_a + area_b - inter)

    existing = list(boxes)
    merged = list(ocr_results)
    passes = 0
    for b in sorted(boxes, key=lambda z: z[0]):
        if passes >= max_passes:
            break
        ymin, xmin, ymax, xmax = b
        h = ymax - ymin
        # Only content-area boxes that are tall for a line and span the name column.
        if h < 1.35 * med or (xmax - xmin) < 2.0 * med:
            continue
        if ymin < 0.10 * img_h or ymax > 0.92 * img_h:
            continue
        y0 = int(max(0, ymin - 0.20 * h))
        y1 = int(min(img_h, ymax + 0.80 * med))
        x0 = int(max(0, min(bb[1] for bb in boxes) - 12))
        x1 = int(min(img_w, max(bb[3] for bb in boxes) + 12))
        strip = img[y0:y1, x0:x1]
        if strip.size == 0:
            continue
        passes += 1
        s_res, _ = engine(strip)
        for r in (s_res or []):
            pts, text, conf = r[0], r[1], r[2]
            sy0 = min(p[1] for p in pts) + y0
            sx0 = min(p[0] for p in pts) + x0
            sy1 = max(p[1] for p in pts) + y0
            sx1 = max(p[0] for p in pts) + x0
            cand = [sy0, sx0, sy1, sx1]
            if any(_iou(cand, ex) > 0.20 for ex in existing):
                continue
            existing.append(cand)
            merged.append(([[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]], text, conf))
    return merged


def process_uploaded_document(
    image_path: str,
    doc_id: str = None,
    crops_base_dir: str = "assets/crops",
    scan_mode: str = "camscanner_bw",
    processed_image_out_path: str = None,
    scan_rois: dict = None,
):
    """
    Performs dynamic OCR via local RapidOCR ONNX model (offline, local CPU),
    applies wide-range deskew + optional CamScanner Black & White document scan,
    optionally focuses strictly on custom `name_box` & `qty_box` camera ROIs,
    detects table slope & column bands, clusters separated rows, crops source fields,
    and flags ambiguous/unreadable Qty or inconsistent PLU without silent guessing.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Uploaded file not found: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not decode image at: {image_path}")

    # Auto-Orientation, 4-Point Perspective Transform & Wide-Range Deskew ([-25°, +25°])
    img, preproc_meta = auto_deskew_and_straighten(img, scan_rois=scan_rois)
    active_rois = preproc_meta.get("transformed_rois")
    h, w = img.shape[:2]
    is_bw_scan = str(scan_mode or "camscanner_bw").strip().lower() in ("camscanner_bw", "bw", "hitam_putih")

    if not doc_id:
        doc_id = "upload_" + str(int(datetime.datetime.now(datetime.timezone.utc).timestamp() * 1000))

    doc_crop_dir = os.path.join(crops_base_dir, doc_id)
    os.makedirs(doc_crop_dir, exist_ok=True)

    # 1. Run local RapidOCR engine with smart multi-orientation search
    ocr_boxes = []
    all_detected_text = ""

    if RAPID_OCR_ENGINE is not None:
        best_img = img
        orient_img = img
        best_rois = active_rois
        best_results = []
        try:
            # Compute illumination flattening ONCE and share across CamScanner B&W & 1-pass Stage-1
            pre_flat = flatten_illumination(img)
            enh_first = enhance_dotmatrix_for_stage1(img, pre_flat=pre_flat)
            stage1_input = _mask_outside_custom_rois(enh_first, best_rois) if best_rois else enh_first
            ocr_results, _ = RAPID_OCR_ENGINE(stage1_input)
            best_results = ocr_results or []
            best_img = stage1_input
            # Fast orientation search:
            # 1) If almost no boxes found (<4), test 90/180/270 rotations.
            # 2) If boxes were found but upright Form 4T keywords are missing (<3 hits),
            #    the sheet was rotated 180 deg upside-down (e.g. tilted right before 90 CW) -> test 180 deg flip.
            upright_hits = _count_upright_form4t_hits(best_results)
            best_hits = upright_hits
            oh, ow = img.shape[:2]
            for rot in [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]:
                if len(best_results) >= 12 and best_hits >= 3:
                    # The upright read is already conclusive (enough boxes + upright Form 4T
                    # keywords): a rotated copy can only burn a full OCR pass (~2-3s), or on
                    # noise win on box count and pick a worse read. Checked BEFORE the OCR.
                    break
                cand = cv2.rotate(img, rot)
                cand_rois = transform_roi_bboxes_quarter(active_rois, oh, ow, rot) if active_rois else None
                cand_enh = enhance_dotmatrix_for_stage1(cand)
                cand_input = _mask_outside_custom_rois(cand_enh, cand_rois) if cand_rois else cand_enh
                c_res, _ = RAPID_OCR_ENGINE(cand_input)
                c_res = c_res or []
                c_hits = _count_upright_form4t_hits(c_res)
                if (len(c_res) > len(best_results)) or (len(c_res) == len(best_results) and c_hits > best_hits):
                    best_results = c_res
                    best_hits = c_hits
                    best_img = cand_input
                    orient_img = cand
                    best_rois = cand_rois
                    upright_hits = c_hits
            active_rois = best_rois

            if orient_img is not img:
                pre_flat = flatten_illumination(orient_img)
            bw_scan_img = camscanner_bw_scan(orient_img, pre_flat=pre_flat) if is_bw_scan else None
            if bw_scan_img is not None and processed_image_out_path:
                os.makedirs(os.path.dirname(os.path.abspath(processed_image_out_path)), exist_ok=True)
                cv2.imwrite(processed_image_out_path, bw_scan_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

            # Only run raw fallback pass if 1-pass enhanced OCR found fewer than 18 boxes
            if len(best_results) < 18:
                try:
                    raw_cand = _mask_outside_custom_rois(orient_img, active_rois) if active_rois else orient_img
                    c_res, _ = RAPID_OCR_ENGINE(raw_cand)
                    if c_res and len(c_res) > len(best_results):
                        best_results = c_res
                        best_img = raw_cand
                except Exception:
                    pass
            img = best_img
            h, w = img.shape[:2]
            # Recover lines merged into over-tall detector boxes (adjacent rows too close).
            try:
                best_results = _rescue_merged_tall_lines(RAPID_OCR_ENGINE, img, best_results)
            except Exception as rescue_err:
                print(f"Tall-line rescue warning: {rescue_err}")
            if best_results:
                all_detected_text = " ".join([r[1] for r in best_results])
                for r in best_results:
                    pts, text, conf = r[0], r[1], r[2]
                    ymin = min(p[1] for p in pts)
                    xmin = min(p[0] for p in pts)
                    ymax = max(p[1] for p in pts)
                    xmax = max(p[0] for p in pts)
                    ocr_boxes.append({"box": [ymin, xmin, ymax, xmax], "text": text, "conf": float(conf)})
        except Exception as ocr_err:
            print(f"RapidOCR warning: {ocr_err}")
    elif is_bw_scan and processed_image_out_path:
        bw_scan_img = camscanner_bw_scan(img)
        os.makedirs(os.path.dirname(os.path.abspath(processed_image_out_path)), exist_ok=True)
        cv2.imwrite(processed_image_out_path, bw_scan_img, [cv2.IMWRITE_JPEG_QUALITY, 94])

    # 2. Extract dynamic rows from real detected OCR boxes - NO dummy substitution
    from form4t_metadata import extract_metadata_from_full_image

    ba_meta = extract_metadata_from_full_image(
        orient_img if RAPID_OCR_ENGINE is not None else img,
        RAPID_OCR_ENGINE,
        full_ocr_boxes=ocr_boxes if not active_rois else None,
        table_rois=active_rois,
    )

    if ocr_boxes:
        dyn_rows, dyn_qty, dyn_quar, reconciliation = _extract_dynamic_rows_from_ocr(
            img, ocr_boxes, doc_id, doc_crop_dir, custom_rois=active_rois
        )
        if dyn_rows:
            now_time = datetime.datetime.now().strftime("%H:%M:%S")
            doc_payload = {
                "id": doc_id,
                "doc_id": doc_id,
                "name": f"Scan Dinamis ({len(dyn_rows)} Baris)",
                "signature": ba_meta.get("jam_cetak") or "dynamic",
                "timestamp": now_time,
                "total_rows": len(dyn_rows),
                "total_qty": dyn_qty,
                "quarantined_count": dyn_quar,
                "total_reconciliation": reconciliation,
                "capture_quality": preproc_meta.get("quality"),
                "deskew_angle": preproc_meta.get("angle", 0.0),
                "scan_mode": "camscanner_bw" if is_bw_scan else "original",
                "custom_rois": active_rois,
                "berita_acara": ba_meta,
                "rows": dyn_rows,
            }
            audit_summary = compute_audit_verification_summary(doc_payload)
            doc_payload["audit_status"] = audit_summary["audit_status"]
            doc_payload["is_fully_verified"] = audit_summary["is_fully_verified"]
            return doc_payload

    # Honest empty scan result: never substitute synthetic mock items when OCR has no rows
    now_time = datetime.datetime.now().strftime("%H:%M:%S")
    return {
        "id": doc_id,
        "doc_id": doc_id,
        "name": "Scan Form 4T (Teks Tidak Terdeteksi)",
        "signature": ba_meta.get("jam_cetak") or "unrecognized",
        "berita_acara": ba_meta,
        "timestamp": now_time,
        "total_rows": 0,
        "total_qty": 0,
        "quarantined_count": 0,
        "total_reconciliation": {
            "declared_total": None,
            "calculated_total": 0,
            "discrepancy": 0,
            "is_balanced": False,
            "status": "Teks tidak terdeteksi pada kertas. Pastikan kertas berada di dalam kotak scanner."
        },
        "rows": [],
        "audit_status": "BELUM_TERBACA",
        "is_fully_verified": False,
    }
