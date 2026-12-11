"""
Tests for Hybrid Dual-Track HTR (Handwritten Text Recognition),
bottom-of-table addendum row detection, +Tambah Baris API, and dynamic SQLite catalog.
"""

import os
import tempfile
import numpy as np
import cv2
from fastapi.testclient import TestClient

from dynamic_parser import extract_structured_table_rows
from htr_engine import is_likely_ballpoint_handwriting, preprocess_htr_crop
from ocr_engine import _apply_htr_track2_fallback
from catalog_matcher import match_product_catalog
from database import init_db, save_document, add_catalog_item, delete_catalog_item
from server_api import app


def test_ballpoint_ink_detector_distinguishes_blue_pen_vs_dotmatrix():
    # White paper with blue ballpoint strokes
    blue_img = np.full((40, 120, 3), 240, dtype=np.uint8)
    cv2.putText(blue_img, "12", (20, 30), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.9, (170, 40, 20), 2)
    assert is_likely_ballpoint_handwriting(blue_img) is True

    # White paper with greyscale dot-matrix ink
    grey_img = np.full((40, 120, 3), 240, dtype=np.uint8)
    cv2.putText(grey_img, "12", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 50), 2)
    assert is_likely_ballpoint_handwriting(grey_img) is False


def test_preprocess_htr_crop_shape_and_range():
    img = np.full((36, 100, 3), 235, dtype=np.uint8)
    cv2.putText(img, "ROTI", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 40, 20), 2)
    arr = preprocess_htr_crop(img, target_h=48, target_w=384)
    assert arr.shape == (1, 1, 48, 384)
    assert arr.dtype == np.float32
    assert float(arr.min()) >= -1.01 and float(arr.max()) <= 1.01


def test_addendum_row_below_printed_table_is_preserved_before_signature():
    ocr_boxes = [
        {"text": "PLU", "box": [100, 40, 120, 90], "conf": 0.98},
        {"text": "NAMA BARANG", "box": [100, 120, 120, 280], "conf": 0.98},
        {"text": "QTY", "box": [100, 560, 120, 620], "conf": 0.98},
        # Printed row 1
        {"text": "100101 SARI ROTI TAWAR KUPAS", "box": [150, 40, 174, 340], "conf": 0.96},
        {"text": "24", "box": [150, 570, 174, 610], "conf": 0.95},
        # Printed row 2
        {"text": "100102 SARI ROTI SW COKLAT 49G", "box": [190, 40, 214, 350], "conf": 0.96},
        {"text": "15", "box": [190, 570, 214, 610], "conf": 0.94},
        # Handwritten addendum row below last printed row (does NOT match SARI ROTI regex)
        {"text": "PANDAN MANIS BARU", "box": [245, 45, 270, 260], "conf": 0.72},
        {"text": "12", "box": [245, 570, 270, 610], "conf": 0.74},
        # Signature footer block below addendum
        {"text": "DITERIMA", "box": [340, 100, 365, 220], "conf": 0.95},
        {"text": "DISETUJUI", "box": [340, 450, 365, 570], "conf": 0.95},
    ]
    rows = extract_structured_table_rows(ocr_boxes, img_width=800, img_height=500)
    assert len(rows) == 3
    assert rows[0]["qty"] == 24
    assert rows[1]["qty"] == 15
    assert rows[2].get("is_addendum_zone") is True
    assert "PANDAN MANIS" in rows[2]["raw_ocr_name"].upper() or "PANDAN MANIS" in rows[2]["name"].upper()
    assert rows[2]["qty"] == 12


def test_track2_zero_degradation_and_quarantine_review():
    grey_img = np.full((200, 700, 3), 240, dtype=np.uint8)
    # High-confidence printed row -> Track 2 MUST NOT trigger
    printed_parsed = {
        "plu": "100101",
        "name": "SARI ROTI TAWAR KUPAS",
        "qty": 24,
        "conf": "95.0%",
        "confs": [0.95],
        "candidates": [24],
        "status": "CONFIRMED",
        "note": "Terbaca tegas.",
        "catalog_matched": True,
    }
    res_printed = _apply_htr_track2_fallback(grey_img, dict(printed_parsed), (20, 60, 20, 300), (20, 60, 500, 600))
    assert res_printed["status"] == "CONFIRMED"
    assert res_printed.get("htr_used") is not True

    # Addendum zone row -> MUST become QUARANTINE_REVIEW with required HTR note
    add_parsed = {
        "plu": "-",
        "name": "ROTI BARU COKLAT",
        "qty": 12,
        "conf": "74.0%",
        "confs": [0.74],
        "candidates": [12],
        "status": "QUARANTINE",
        "note": "",
        "is_addendum_zone": True,
    }
    res_add = _apply_htr_track2_fallback(grey_img, add_parsed, (20, 60, 20, 300), (20, 60, 500, 600))
    assert res_add["status"] == "QUARANTINE_REVIEW"
    assert res_add["note"] == "Terdeteksi tulisan tangan (HTR) — perlu cek"


def test_dynamic_catalog_and_manual_add_row_endpoints():
    init_db()
    client = TestClient(app)

    # 1. Add new SKU dynamically without rebuild
    res_cat = client.post(
        "/api/catalog",
        json={"plu": "999888", "name": "SARI ROTI PANDAN COKLAT", "unit": "BAG", "standard_conv": "1 * 1"},
    )
    assert res_cat.status_code == 200
    assert any(it["plu"] == "999888" for it in res_cat.json()["catalog"])

    # Verify catalog_matcher immediately picks up the new SQLite SKU
    m = match_product_catalog("SARI ROTI PANDAN COKLAT")
    assert m["plu"] == "999888"

    # Cleanup test SKU
    client.delete("/api/catalog/999888")

    # 2. Manual + Tambah Baris on a document
    doc_id = "test_htr_manual_doc"
    save_document(
        {"doc_id": doc_id, "name": "Test HTR Doc", "filename": "test.jpg", "image_path": ""},
        [{"id": 1, "plu": "100101", "name": "SARI ROTI TAWAR KUPAS", "unit": "BAG", "qty": 10, "status": "CONFIRMED"}],
    )
    res_add = client.post(
        f"/api/documents/{doc_id}/rows",
        json={"plu": "-", "name": "ROTI BARU KEJU", "qty": 7, "unit": "BAG"},
    )
    assert res_add.status_code == 200
    doc = res_add.json()["document"]
    assert doc["total_rows"] == 2
    assert doc["total_qty"] == 17
    assert any(r["name"] == "ROTI BARU KEJU" and r["qty"] == 7 for r in doc["rows"])
    client.delete(f"/api/documents/{doc_id}")


def test_total_constrained_htr_candidates_resolves_unique_swap():
    from ocr_engine import _apply_total_constrained_htr_candidates

    rows = [
        {"id": 1, "qty": 20, "status": "CONFIRMED", "htr_used": False, "candidates": [20], "confs": [0.98], "note": ""},
        {"id": 2, "qty": 11, "status": "QUARANTINE_REVIEW", "htr_used": True, "candidates": [11, 17, 71], "confs": [0.42, 0.35, 0.08], "note": "HTR"},
    ]
    # Declared total is 37 -> only 20 + 17 = 37 matches uniquely
    changed = _apply_total_constrained_htr_candidates(rows, declared_total=37)
    assert changed is True
    assert rows[1]["qty"] == 17
    assert rows[1]["candidates"][0] == 17
    assert "37 pcs" in rows[1]["note"]

    # Ambiguous case: two rows both have [10, 20] and gap is 10 -> must NOT auto-swap
    ambig = [
        {"id": 1, "qty": 10, "status": "QUARANTINE_REVIEW", "htr_used": True, "candidates": [10, 20], "confs": [0.5, 0.4], "note": ""},
        {"id": 2, "qty": 10, "status": "QUARANTINE_REVIEW", "htr_used": True, "candidates": [10, 20], "confs": [0.5, 0.4], "note": ""},
    ]
    assert _apply_total_constrained_htr_candidates(ambig, declared_total=30) is False
    assert ambig[0]["qty"] == 10 and ambig[1]["qty"] == 10


def test_htr_used_persisted_and_archived_on_operator_confirm(tmp_path):
    import server_api
    import self_learning_dataset
    from database import get_document_by_id

    init_db()
    client = TestClient(server_api.app)
    doc_id = "test_htr_archive_doc"
    crop_dir = os.path.join(server_api.BASE_DIR, "assets", "crops", doc_id)
    os.makedirs(crop_dir, exist_ok=True)
    qty_p = os.path.join(crop_dir, "qty_01.png")
    name_p = os.path.join(crop_dir, "name_01.jpg")
    cv2.imwrite(qty_p, np.full((32, 96, 3), 235, dtype=np.uint8))
    cv2.imwrite(name_p, np.full((48, 240, 3), 235, dtype=np.uint8))

    save_document(
        {"doc_id": doc_id, "name": "Test HTR Archive", "filename": "t.jpg", "image_path": ""},
        [{
            "id": 1,
            "plu": "-",
            "name": "PANDAN BARU",
            "unit": "BAG",
            "qty": 11,
            "status": "QUARANTINE_REVIEW",
            "htr_used": True,
            "note": "Terdeteksi tulisan tangan (HTR) — perlu cek",
            "qty_crop_url": f"assets/crops/{doc_id}/qty_01.png",
            "name_crop_url": f"assets/crops/{doc_id}/name_01.jpg",
        }],
    )
    loaded = get_document_by_id(doc_id)
    assert loaded["rows"][0]["htr_used"] is True

    res = client.post(f"/api/documents/{doc_id}/rows/1/confirm", json={"confirmed_qty": 17})
    assert res.status_code == 200
    stats = self_learning_dataset.get_htr_dataset_stats()
    assert stats["handwritten_digits_count"] >= 1
    assert stats["handwritten_lines_count"] >= 1

    st_res = client.get("/api/self-learning/status")
    assert st_res.status_code == 200
    assert "htr_dataset" in st_res.json()
    client.delete(f"/api/documents/{doc_id}")
