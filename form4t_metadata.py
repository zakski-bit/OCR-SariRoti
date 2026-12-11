"""
Form 4T Header Metadata & Signature Block Extractor.

Extracts printed/handwritten Form 4T header metadata (`NOMOR TPP`, `NAMA WH`,
`TGL RETUR`, `TELEPON`, `Jam Cetak`), footer `Tempat / Hari / Tanggal`, and the
three signature blocks (`Dibuat`, `Disetujui`, `Diterima` — including cropped
handwritten signature images when present on the sheet).
"""

from __future__ import annotations

import base64
import copy
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


_INDONESIAN_DAYS = (
    "SENIN",
    "SELASA",
    "RABU",
    "KAMIS",
    "JUMAT",
    "JUM'AT",
    "SABTU",
    "MINGGU",
)

_SIGNATURE_SLOT_DEFAULTS = {
    "dibuat": {"label": "Dibuat Oleh", "role": "Operator Retur Gudang", "name": "", "image_data": ""},
    "disetujui": {"label": "Disetujui Oleh", "role": "Kepala Distribusi & Logistik", "name": "", "image_data": ""},
    "diterima": {"label": "Diterima Oleh", "role": "Penerima / QC Gudang", "name": "", "image_data": ""},
}

_HEADER_FIELD_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("nomor_tpp", ("NOMOR TPP", "NO TPP", "NO. TPP", "NOMOR.TPP")),
    ("nama_wh", ("NAMA WH", "NAMA.WH", "WAREHOUSE")),
    ("tgl_retur", ("TGL. RETUR", "TGL RETUR", "TGL.RETUR", "TANGGAL RETUR")),
    ("telepon", ("TELEPON", "TELP", "NO TELP")),
    ("jam_cetak", ("JAM CETAK", "WAKTU CETAK")),
)


def default_berita_acara() -> Dict[str, Any]:
    return {
        "nomor_tpp": "",
        "nama_wh": "",
        "tgl_retur": "",
        "telepon": "",
        "jam_cetak": "",
        "tempat": "",
        "hari": "",
        "tanggal_ttd": "",
        "signatures": copy.deepcopy(_SIGNATURE_SLOT_DEFAULTS),
    }


def normalize_berita_acara(raw: Any) -> Dict[str, Any]:
    out = default_berita_acara()
    if not isinstance(raw, dict):
        return out

    for k in ("nomor_tpp", "nama_wh", "tgl_retur", "telepon", "jam_cetak", "tempat", "hari", "tanggal_ttd"):
        val = raw.get(k)
        if val is not None:
            out[k] = str(val).strip()

    raw_sigs = raw.get("signatures")
    if isinstance(raw_sigs, dict):
        for slot_key, defaults in _SIGNATURE_SLOT_DEFAULTS.items():
            s_in = raw_sigs.get(slot_key)
            if isinstance(s_in, dict):
                out["signatures"][slot_key] = {
                    "label": str(s_in.get("label") or defaults["label"]).strip() or defaults["label"],
                    "role": str(s_in.get("role") if s_in.get("role") is not None else defaults["role"]).strip(),
                    "name": str(s_in.get("name") or "").strip(),
                    "image_data": str(s_in.get("image_data") or "").strip(),
                }
    return out


def _box_coords(box_dict: Dict[str, Any]) -> Tuple[float, float, float, float]:
    b = box_dict.get("box") or [0, 0, 0, 0]
    ymin, xmin, ymax, xmax = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return ymin, xmin, ymax, xmax


def _clean_extracted_value(val: str) -> str:
    txt = str(val or "").strip()
    txt = re.sub(r"^[\s:;=\-!|'\"]+", "", txt).strip()
    txt = re.sub(r"[\s:;=\-!|'\"]+$", "", txt).strip()
    if not txt or not re.search(r"[A-Za-z0-9]", txt):
        return ""
    return txt


def _looks_like_header_keyword(text_upper: str) -> bool:
    for _, kws in _HEADER_FIELD_PATTERNS:
        if any(kw in text_upper for kw in kws):
            return True
    return False


def _infer_table_bounds(ocr_boxes: List[Dict[str, Any]], img_h: int) -> Tuple[float, float]:
    col_hdrs = [
        b
        for b in ocr_boxes
        if any(
            kw in str(b.get("text", "")).upper()
            for kw in ("PLU", "NAMA BARANG", "NAMABARANG", "QTY", "KONVERSI", "NO BATCH", "EXP DATE")
        )
    ]
    top_y = min((_box_coords(b)[0] for b in col_hdrs), default=img_h * 0.25)

    footer_anchors = [
        b
        for b in ocr_boxes
        if re.search(r"\b(TOTAL|DIBUAT|DISETUJUI|DITERIMA|MENGETAHUI|DIPERIKSA)\b", str(b.get("text", "")).upper())
    ]
    if footer_anchors:
        bottom_y = min(_box_coords(b)[0] for b in footer_anchors) - 8.0
    else:
        bottom_y = img_h * 0.78
    if bottom_y <= top_y + 40:
        bottom_y = max(top_y + 60, img_h * 0.78)
    return float(top_y), float(bottom_y)


def _extract_header_fields(header_boxes: List[Dict[str, Any]]) -> Dict[str, str]:
    out = {k: "" for k, _ in _HEADER_FIELD_PATTERNS}
    enriched = []
    for b in header_boxes:
        ymin, xmin, ymax, xmax = _box_coords(b)
        txt = str(b.get("text") or "").strip()
        if not txt:
            continue
        enriched.append(
            {
                "text": txt,
                "up": txt.upper(),
                "ymin": ymin,
                "xmin": xmin,
                "ymax": ymax,
                "xmax": xmax,
                "yc": 0.5 * (ymin + ymax),
                "h": max(8.0, ymax - ymin),
            }
        )

    for b in enriched:
        for field_key, keywords in _HEADER_FIELD_PATTERNS:
            if out[field_key]:
                continue
            matched_kw = next((kw for kw in keywords if kw in b["up"]), None)
            if not matched_kw:
                continue

            # 1) Check inline value after keyword / colon in the same box
            idx = b["up"].find(matched_kw)
            tail = b["text"][idx + len(matched_kw):]
            inline_val = _clean_extracted_value(tail)
            if inline_val:
                out[field_key] = inline_val
                continue

            # 2) Otherwise look for boxes on the same horizontal line to the right
            line_tol = max(14.0, b["h"] * 0.85)
            right_peers = sorted(
                [
                    p
                    for p in enriched
                    if p is not b
                    and abs(p["yc"] - b["yc"]) <= line_tol
                    and p["xmin"] >= (b["xmax"] - 18.0)
                    and not _looks_like_header_keyword(p["up"])
                ],
                key=lambda x: x["xmin"],
            )
            if right_peers:
                joined = " ".join(p["text"] for p in right_peers)
                cleaned = _clean_extracted_value(joined)
                if cleaned:
                    out[field_key] = cleaned

    # Fallback time match if Jam Cetak label was faint but HH:MM:SS stands alone in header
    if not out["jam_cetak"]:
        for b in enriched:
            m = re.search(r"\b(\d{2}:\d{2}:\d{2})\b", b["text"])
            if m:
                out["jam_cetak"] = m.group(1)
                break
    return out


def _parse_location_day_date(footer_boxes: List[Dict[str, Any]]) -> Tuple[str, str, str]:
    tempat = ""
    hari = ""
    tanggal_ttd = ""

    # Sort top-to-bottom, left-to-right
    sorted_boxes = sorted(footer_boxes, key=lambda b: (_box_coords(b)[0], _box_coords(b)[1]))
    for b in sorted_boxes:
        txt = str(b.get("text") or "").strip()
        up = txt.upper()
        if not txt or re.fullmatch(r"[.,_\-\s20]+", txt):
            continue
        if any(kw in up for kw in ("DIBUAT", "DISETUJUI", "DITERIMA", "DIPERIKSA", "MENGETAHUI", "TOTAL", "AT/FRM")):
            continue
        # Skip pure person names in parentheses like "( Budi Santoso )"
        if txt.startswith("(") and txt.endswith(")"):
            continue

        day_hit = next((d for d in _INDONESIAN_DAYS if re.search(rf"\b{re.escape(d)}\b", up)), None)
        date_hit = re.search(
            r"(\d{1,2}\s*(?:[/\-]\s*\d{1,2}\s*[/\-]\s*\d{2,4}|[A-Za-z]{3,12}\s+\d{4}))",
            txt,
        )
        comma_match = re.match(r"^([A-Za-z][A-Za-z\s.\-]{1,28}),\s*(.+)$", txt)

        if comma_match and (day_hit or date_hit):
            cand_place = _clean_extracted_value(comma_match.group(1))
            rest = comma_match.group(2).strip()
            if cand_place and "..." not in cand_place:
                tempat = cand_place
            if day_hit:
                m_day = re.search(rf"\b{re.escape(day_hit)}\b", rest, re.IGNORECASE)
                if m_day:
                    hari = m_day.group(0).title()
                    rest = (rest[:m_day.start()] + " " + rest[m_day.end():]).strip(" ,")
            if date_hit:
                tanggal_ttd = date_hit.group(1).strip()
            elif rest and "..." not in rest:
                tanggal_ttd = rest
            break

        if day_hit and not hari:
            m_day = re.search(rf"\b{re.escape(day_hit)}\b", txt, re.IGNORECASE)
            if m_day:
                hari = m_day.group(0).title()
        if date_hit and not tanggal_ttd:
            tanggal_ttd = date_hit.group(1).strip()

    return tempat, hari, tanggal_ttd


def _strip_table_lines(roi_gray: np.ndarray) -> np.ndarray:
    """Suppress thin ruled horizontal & vertical table borders, preserving pen ink."""
    inv = 255 - roi_gray
    # Illumination flatten locally
    blur = cv2.GaussianBlur(roi_gray, (21, 21), 0)
    norm = np.clip((roi_gray.astype(np.float32) / np.maximum(blur.astype(np.float32), 20.0)) * 235.0, 0, 255).astype(np.uint8)
    _, ink = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h, w = ink.shape[:2]
    if w >= 40:
        h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(24, w // 3), 1))
        h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, h_kern)
        h_lines = cv2.dilate(h_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        ink = cv2.bitwise_and(ink, cv2.bitwise_not(h_lines))
    if h >= 30:
        v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 2)))
        v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, v_kern)
        v_lines = cv2.dilate(v_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        ink = cv2.bitwise_and(ink, cv2.bitwise_not(v_lines))

    # Suppress dark edges along outer 4px rim
    ink[:4, :] = 0
    ink[-4:, :] = 0
    ink[:, :4] = 0
    ink[:, -4:] = 0
    _ = inv
    return ink


def _crop_signature_png_data_url(region_bgr: np.ndarray) -> str:
    """
    Returns a clean PNG data URL (`data:image/png;base64,...`) if meaningful handwritten
    signature strokes are present inside `region_bgr`, or `""` when the box is blank.
    """
    if region_bgr is None or region_bgr.size == 0:
        return ""
    h, w = region_bgr.shape[:2]
    if h < 20 or w < 30:
        return ""

    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    # Require light paper background so dark desk/bezel shadows never false-trigger TTD auto-crop
    if float(np.percentile(gray, 75)) < 135.0:
        return ""
    # Require noticeable dark foreground against paper background (thin ink may cover <5% of pixels)
    p95 = float(np.percentile(gray, 95))
    p01 = float(np.percentile(gray, 1))
    if (p95 - p01) < 35.0:
        return ""

    ink = _strip_table_lines(gray)
    # Remove isolated 1-2 px paper specks
    ink_clean = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ink_pixels = int(np.count_nonzero(ink_clean))
    area = float(h * w)
    ink_ratio = ink_pixels / max(area, 1.0)
    # Pen signatures are sparse thin strokes (~0.4% to ~18%), never thick solid shadows/stickers
    if ink_pixels < 35 or ink_ratio < 0.004 or ink_ratio > 0.18:
        return ""

    # Reject large solid black blotches/stickers using connected-component fill density
    num_lbls, _, stats, _ = cv2.connectedComponentsWithStats(ink_clean, connectivity=8)
    for idx in range(1, num_lbls):
        comp_w = int(stats[idx, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        comp_area = int(stats[idx, cv2.CC_STAT_AREA])
        bbox_area = max(1, comp_w * comp_h)
        if comp_w > w * 0.25 and comp_h > h * 0.25 and (comp_area / bbox_area) > 0.55:
            return ""

    ys, xs = np.where(ink_clean > 0)
    if len(xs) < 10:
        return ""
    span_w = int(xs.max() - xs.min() + 1)
    span_h = int(ys.max() - ys.min() + 1)
    if span_w < 16 or span_h < 8:
        return ""
    # A dotted/dashed leader line or ruled table border is line-shaped, not a signature
    if span_h < 0.22 * h:
        return ""
    # Real pen strokes have body: at least one tall-ish connected component, dots do not
    min_stroke_h = max(8.0, 0.15 * h)
    if not any(
        int(stats[i, cv2.CC_STAT_HEIGHT]) >= min_stroke_h and int(stats[i, cv2.CC_STAT_AREA]) >= 40
        for i in range(1, num_lbls)
    ):
        return ""

    pad = 8
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + pad + 1)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)

    # Render crisp dark-ink signature on pure white canvas with optional alpha mask
    sig_mask = ink_clean[y1:y2, x1:x2]
    sh, sw = sig_mask.shape[:2]
    rgba = np.full((sh, sw, 4), 255, dtype=np.uint8)
    rgba[:, :, 0] = 20
    rgba[:, :, 1] = 24
    rgba[:, :, 2] = 38
    rgba[:, :, 3] = sig_mask  # smooth ink silhouette on transparent background

    # Scale cleanly up/down to max 340x120 for compact DB storage & sharp printing
    max_w, max_h = 340, 120
    scale = min(max_w / max(sw, 1), max_h / max(sh, 1), 1.6)
    if abs(scale - 1.0) > 0.05:
        rgba = cv2.resize(rgba, (max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".png", rgba)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


_SIGNATURE_SLOTS = ("diterima", "disetujui", "dibuat")
_SLOT_KEYWORDS = {
    "dibuat": ("DIBUAT",),
    "disetujui": ("DISETUJUI", "MENGETAHUI", "DIPERIKSA"),
    "diterima": ("DITERIMA",),
}
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z .'\-]*$")


def _clean_signature_name(txt: str) -> str:
    """Strip OCR dot leaders/brackets and reject document codes posing as names."""
    name = re.sub(r"^[.\s()\[\]]+|[.\s()\[\]]+$", "", str(txt or ""))
    if len(name) < 3 or "/" in name or not _NAME_RE.match(name):
        return ""
    return name


def _extract_signatures(
    img_bgr: Optional[np.ndarray],
    footer_boxes: List[Dict[str, Any]],
    footer_y_start: float,
) -> Dict[str, Dict[str, str]]:
    sigs = copy.deepcopy(_SIGNATURE_SLOT_DEFAULTS)
    if img_bgr is None or img_bgr.size == 0:
        return sigs

    img_h, img_w = img_bgr.shape[:2]

    found: Dict[str, Tuple[float, float, float]] = {}  # slot -> (xc, ymin, ymax)
    for b in footer_boxes:
        ymin, xmin, ymax, xmax = _box_coords(b)
        up = str(b.get("text") or "").upper()
        for slot, kws in _SLOT_KEYWORDS.items():
            if slot in found:
                continue
            if any(kw in up for kw in kws):
                found[slot] = (0.5 * (xmin + xmax), ymin, ymax)
                break

    # No signature header => photo has no footer block, never crop desk shadows as TTD
    if not found:
        return sigs

    # Column centers: known labels pin the geometry, missing ones are extrapolated on the
    # fixed form layout order (diterima, disetujui, dibuat) so a single lost label
    # (e.g. hidden under a signature stroke) no longer drops a whole column.
    known = [(_SIGNATURE_SLOTS.index(s), found[s][0]) for s in found]
    if len(known) > 1:
        step = float(np.median([(c2 - c1) / (i2 - i1) for i1, c1 in known for i2, c2 in known if i2 > i1]))
    else:
        step = img_w * 0.26
    step = step if abs(step) > img_w * 0.12 else img_w * 0.26

    centers: Dict[str, float] = {}
    for slot in _SIGNATURE_SLOTS:
        if slot in found:
            centers[slot] = found[slot][0]
            continue
        idx = _SIGNATURE_SLOTS.index(slot)
        near_idx, near_c = min(known, key=lambda k: abs(k[0] - idx))
        centers[slot] = near_c + step * (idx - near_idx)

    lbl_ymax = float(np.median([found[s][2] for s in found]))
    lbl_ymin = float(np.median([found[s][1] for s in found]))

    for slot, xc in centers.items():
        half = 0.5 * abs(step)
        x1 = int(max(0.0, xc - half))
        x2 = int(min(float(img_w), xc + half))
        if x2 - x1 < 40:
            continue

        # Printed/handwritten signer name sits right under its own label
        name_candidates = []
        for b in footer_boxes:
            ymin, xmin, ymax, xmax = _box_coords(b)
            box_xc = 0.5 * (xmin + xmax)
            txt = str(b.get("text") or "")
            up = txt.upper()
            if not (x1 <= box_xc <= x2) or ymin <= lbl_ymax + 10 or ymin >= lbl_ymin + img_h * 0.12:
                continue
            if any(kw in up for kw in ("DIBUAT", "DISETUJUI", "DITERIMA", "DIPERIKSA", "MENGETAHUI", "AT/FRM", "TOTAL")):
                continue
            cleaned_name = _clean_signature_name(txt)
            if cleaned_name:
                name_candidates.append((ymin, cleaned_name))

        name_candidates.sort(key=lambda t: t[0])
        sig_y1 = int(max(0.0, lbl_ymax + 6))
        if name_candidates:
            sigs[slot]["name"] = name_candidates[0][1]
            sig_y2 = int(max(sig_y1 + 24, name_candidates[0][0] - 4))
        else:
            # Blank column: scan only a signature-sized band, never a tall empty strip
            sig_y2 = int(min(float(img_h), lbl_ymax + max(24.0, 2.2 * (lbl_ymax - lbl_ymin))))
        sig_y2 = min(img_h, sig_y2)

        if sig_y2 - sig_y1 >= 24:
            margin_x = max(8, int((x2 - x1) * 0.08))
            cx1 = min(x2 - 1, x1 + margin_x)
            cx2 = max(cx1 + 1, x2 - margin_x)
            region = img_bgr[sig_y1:sig_y2, cx1:cx2]
            sigs[slot]["image_data"] = _crop_signature_png_data_url(region)

    return sigs


def _refine_footer_boxes(
    img_bgr: Optional[np.ndarray],
    ocr_engine: Any,
    boxes: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Re-OCR the bottom band at higher resolution: signature labels/names are small and the
    full-page pass routinely loses the ones overlapped by pen strokes.
    """
    merged: List[Dict[str, Any]] = list(boxes or [])
    if img_bgr is None or img_bgr.size == 0 or ocr_engine is None:
        return merged
    img_h, img_w = img_bgr.shape[:2]
    y0 = int(img_h * 0.68)
    strip = img_bgr[y0:, :]
    if strip.shape[0] < 40 or strip.shape[1] < 40:
        return merged
    scale = min(3.0, 3000.0 / float(img_w))
    if scale < 1.2:
        return merged
    zoomed = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    try:
        res, _ = ocr_engine(zoomed)
    except Exception:
        return merged
    for r in res or []:
        pts, txt, conf = r[0], str(r[1] or "").strip(), float(r[2])
        if not txt or conf < 0.5:
            continue
        ymin = min(p[1] for p in pts) / scale + y0
        xmin = min(p[0] for p in pts) / scale
        ymax = max(p[1] for p in pts) / scale + y0
        xmax = max(p[0] for p in pts) / scale
        dup = False
        for b in merged:
            by, bx, _, _ = _box_coords(b)
            if abs(ymin - by) < img_h * 0.012 and abs(xmin - bx) < img_w * 0.03:
                # Same line seen by both passes: the zoomed read is usually cleaner
                if len(txt) > len(str(b.get("text") or "")):
                    b["text"] = txt
                dup = True
                break
        if not dup:
            merged.append({"box": [ymin, xmin, ymax, xmax], "text": txt, "conf": conf})
    return merged


def extract_berita_acara_metadata(
    img_bgr: Optional[np.ndarray],
    ocr_boxes: List[Dict[str, Any]],
    table_top_y: Optional[float] = None,
    table_bottom_y: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Extracts structured Form 4T header metadata, footer date/location, and cropped
    signature images from OCR boxes + upright sheet image.
    """
    out = default_berita_acara()
    img_h = img_bgr.shape[0] if (img_bgr is not None and img_bgr.size > 0) else 1600
    inferred_top, inferred_bot = _infer_table_bounds(ocr_boxes or [], img_h)
    top_y = float(table_top_y) if table_top_y is not None else inferred_top
    bot_y = float(table_bottom_y) if table_bottom_y is not None else inferred_bot

    header_boxes = [b for b in (ocr_boxes or []) if _box_coords(b)[2] <= top_y + 12.0]
    footer_boxes = [b for b in (ocr_boxes or []) if _box_coords(b)[0] >= bot_y]

    hdr = _extract_header_fields(header_boxes)
    out.update(hdr)

    tempat, hari, tanggal_ttd = _parse_location_day_date(footer_boxes)
    out["tempat"] = tempat
    out["hari"] = hari
    out["tanggal_ttd"] = tanggal_ttd
    out["signatures"] = _extract_signatures(img_bgr, footer_boxes, bot_y)
    return out


def extract_metadata_from_full_image(
    orient_img_bgr: Optional[np.ndarray],
    rapid_ocr_engine: Any,
    full_ocr_boxes: Optional[List[Dict[str, Any]]] = None,
    table_rois: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Ensures metadata & signatures are extracted even when custom camera table ROIs
    (`name_box` & `qty_box`) masked the top header and bottom signature bands.
    """
    if orient_img_bgr is None or orient_img_bgr.size == 0:
        return default_berita_acara()

    h, w = orient_img_bgr.shape[:2]
    _ = w
    roi_name = (table_rois or {}).get("name_box") if isinstance(table_rois, dict) else None
    roi_qty = (table_rois or {}).get("qty_box") if isinstance(table_rois, dict) else None
    has_rois = (
        isinstance(roi_name, (list, tuple)) and len(roi_name) == 4
    ) or (
        isinstance(roi_qty, (list, tuple)) and len(roi_qty) == 4
    )

    if not has_rois and full_ocr_boxes:
        return extract_berita_acara_metadata(
            orient_img_bgr,
            _refine_footer_boxes(orient_img_bgr, rapid_ocr_engine, full_ocr_boxes),
        )

    # Custom ROIs were active -> scan ONLY top & bottom unmasked strips via RapidOCR
    collected: List[Dict[str, Any]] = list(full_ocr_boxes or [])
    if rapid_ocr_engine is not None:
        ys_top = ([float(roi_name[0])] if isinstance(roi_name, (list, tuple)) and len(roi_name) == 4 else []) + (
            [float(roi_qty[0])] if isinstance(roi_qty, (list, tuple)) and len(roi_qty) == 4 else []
        )
        ys_bot = ([float(roi_name[2])] if isinstance(roi_name, (list, tuple)) and len(roi_name) == 4 else []) + (
            [float(roi_qty[2])] if isinstance(roi_qty, (list, tuple)) and len(roi_qty) == 4 else []
        )
        top_cut = int(min(h * 0.40, max(60.0, (min(ys_top) + 28.0) if ys_top else h * 0.30)))
        bot_cut = int(max(h * 0.55, min(float(h - 40), (max(ys_bot) - 10.0) if ys_bot else h * 0.72)))

        for y_off, strip in ((0, orient_img_bgr[:top_cut, :]), (bot_cut, orient_img_bgr[bot_cut:, :])):
            if strip.size == 0 or strip.shape[0] < 24:
                continue
            try:
                res, _ = rapid_ocr_engine(strip)
                for r in res or []:
                    pts, txt, conf = r[0], r[1], r[2]
                    ymin = min(p[1] for p in pts) + y_off
                    xmin = min(p[0] for p in pts)
                    ymax = max(p[1] for p in pts) + y_off
                    xmax = max(p[0] for p in pts)
                    collected.append({"box": [ymin, xmin, ymax, xmax], "text": txt, "conf": float(conf)})
            except Exception:
                pass

        return extract_berita_acara_metadata(
            orient_img_bgr,
            _refine_footer_boxes(orient_img_bgr, rapid_ocr_engine, collected),
            table_top_y=float(top_cut - 10),
            table_bottom_y=float(bot_cut),
        )

    return extract_berita_acara_metadata(orient_img_bgr, collected)
