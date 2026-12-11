"""
TDD Test Suite for Full System Upgrade:
1. True Dynamic OCR Pipeline on custom/new receipt images (via dynamic_parser + RapidOCR).
2. Real-time Scientific Benchmark computation from SQLite documents.
3. 100% Offline Frontend (local vendor Tailwind & Lucide, zero external CDN).
4. Data 3 (doc3) SQLite persistence + disk cleanup on DELETE.
5. Dark Mode & Live Camera Scanner UI readiness + Zero animate-pulse.
"""

import os
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from server_api import app, BASE_DIR
from ocr_engine import process_uploaded_document
from evaluator_benchmark import run_scientific_benchmark
from database import save_document, get_document_by_id, delete_document

client = TestClient(app)


def _create_synthetic_receipt(path: str):
    """Creates a crisp synthetic 3-row portrait Form 4T receipt image with known PLU and Qty."""
    img = np.full((1000, 800, 3), 245, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "FORM 4T RETUR BARANG", (40, 60), font, 0.85, (20, 20, 20), 2)
    cv2.putText(img, "NO  PLU     NAMA BARANG                 SAT  QTY", (40, 120), font, 0.5, (30, 30, 30), 2)
    cv2.putText(img, "1   007002  SARI ROTI ZPR CREAMY CKT    BAG  12", (40, 200), font, 0.55, (10, 10, 10), 2)
    cv2.putText(img, "2   009812  SARI ROTI COKLAT KEJU       BAG  45", (40, 280), font, 0.55, (10, 10, 10), 2)
    cv2.putText(img, "3   038732  SARI ROTI KASUR SUSU        BAG  8", (40, 360), font, 0.55, (10, 10, 10), 2)
    cv2.imwrite(path, img)


def test_dynamic_ocr_on_custom_receipt(tmp_path):
    """Verify process_uploaded_document uses dynamic_parser for non-doc1/doc2 images."""
    img_path = str(tmp_path / "custom_receipt.png")
    _create_synthetic_receipt(img_path)
    crops_dir = str(tmp_path / "crops")

    result = process_uploaded_document(
        image_path=img_path,
        doc_id="test_dyn_001",
        crops_base_dir=crops_dir,
    )

    assert result["signature"] == "dynamic"
    assert result["total_rows"] == 3, f"Expected 3 dynamic rows, got {result['total_rows']}"
    assert result["total_qty"] == 65, f"Expected total_qty=65 (12+45+8), got {result['total_qty']}"
    assert os.path.exists(os.path.join(crops_dir, "test_dyn_001", "row_01.jpg"))
    assert os.path.exists(os.path.join(crops_dir, "test_dyn_001", "qty_01.png"))


def test_benchmark_reflects_actual_document():
    """Verify run_scientific_benchmark returns measured=False when unlabelled, and computes actual rows with ground truth."""
    from database import save_ground_truth
    custom_id = "test_bm_custom"
    rows = [
        {"id": 1, "plu": "007002", "name": "SARI ROTI ZPR CREAMY CKT 55G", "unit": "BAG", "qty": 10, "status": "CONFIRMED", "candidates": [10], "confs": [0.99]},
        {"id": 2, "plu": "009812", "name": "SARI ROTI COKLAT KEJU 69G", "unit": "BAG", "qty": 20, "status": "QUARANTINE", "candidates": [20, 28], "confs": [0.60, 0.55]},
        {"id": 3, "plu": "038732", "name": "SARI ROTI KASUR SUSU 180G", "unit": "BAG", "qty": 30, "status": "OPERATOR_CONFIRMED", "candidates": [30, 38], "confs": [0.70, 0.65]},
    ]
    save_document({"doc_id": custom_id, "name": "Test BM", "filename": "bm.jpg", "image_path": "", "total_rows": 3, "total_qty": 60, "quarantined_count": 1}, rows)
    try:
        bm_unlabelled = run_scientific_benchmark(custom_id)
        assert bm_unlabelled["total_samples"] == 3
        assert bm_unlabelled["measured"] is False

        save_ground_truth(custom_id, rows)
        bm = run_scientific_benchmark(custom_id)
        assert bm["total_samples"] == 3
        assert bm["measured"] is True
        method_d = next(m for m in bm["methods"] if m["key"] == "METHOD_D_TRIAGE")
        assert method_d["interventions"] >= 1
    finally:
        delete_document(custom_id)


def test_offline_vendor_assets_and_no_cdn():
    """Verify Tailwind & Lucide are bundled locally and index.html has zero external CDNs."""
    tw_path = os.path.join(BASE_DIR, "assets", "vendor", "tailwindcss.js")
    lc_path = os.path.join(BASE_DIR, "assets", "vendor", "lucide.min.js")
    assert os.path.exists(tw_path) and os.path.getsize(tw_path) > 10000
    assert os.path.exists(lc_path) and os.path.getsize(lc_path) > 10000

    with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    assert "cdn.tailwindcss.com" not in html
    assert "unpkg.com/lucide" not in html
    assert "assets/vendor/tailwindcss.js" in html
    assert "assets/vendor/lucide.min.js" in html
    assert "animate-pulse" not in html


def test_doc3_persisted_and_delete_cleans_disk(tmp_path):
    """Verify doc3 is in SQLite and DELETE /api/documents/{upload_id} removes disk files."""
    res_doc3 = client.get("/api/documents/doc3")
    assert res_doc3.status_code == 200
    assert len(res_doc3.json()["rows"]) == 24

    # Upload a synthetic receipt via API
    img_path = str(tmp_path / "cleanup_test.png")
    _create_synthetic_receipt(img_path)
    with open(img_path, "rb") as f:
        res_up = client.post("/api/upload", files={"file": ("cleanup_test.png", f, "image/png")})
    assert res_up.status_code == 200
    up_data = res_up.json()
    up_id = up_data["doc_id"]
    uploaded_img_rel = up_data["image_url"]
    uploaded_img_abs = os.path.join(BASE_DIR, uploaded_img_rel)
    crop_dir_abs = os.path.join(BASE_DIR, "assets", "crops", up_id)

    assert os.path.exists(uploaded_img_abs)
    assert os.path.isdir(crop_dir_abs)

    # Delete via API
    res_del = client.delete(f"/api/documents/{up_id}")
    assert res_del.status_code == 200
    assert not os.path.exists(uploaded_img_abs), "Uploaded image should be removed from disk"
    assert not os.path.exists(crop_dir_abs), "Crop directory should be removed from disk"


def test_dark_mode_and_camera_ui_present():
    """Verify index.html includes Dark Mode toggle/styles and Live Camera scanner."""
    with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    assert "toggleDarkMode" in html
    assert 'data-theme="dark"' in html
    assert "openCameraModal" in html
    assert "getUserMedia" in html
