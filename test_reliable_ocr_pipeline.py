"""
TDD Verification Suite for Reliable Local OCR, Column-Separated Parsing,
Zero-Guessing Quarantine, Honest CER Evaluation, and QC Workbench UI.
"""

import os
import pytest
from fastapi.testclient import TestClient

from server_api import app
from ocr_engine import process_uploaded_document
from dynamic_parser import (
    detect_column_bands,
    estimate_table_slope,
    cluster_ocr_boxes_to_rows,
    parse_row_fields,
)
from evaluator_benchmark import run_scientific_benchmark
from database import save_document, delete_document

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
client = TestClient(app)


def test_column_detection_and_real_baru_jpeg_separation(tmp_path):
    """
    On upload_1795552388_baru.jpeg (slightly tilted & condensed lines),
    slope-aware + column-separated OCR MUST separate rows cleanly (>30 rows, not 16 merged)
    and align Qty properly without grabbing '1' from Konversi.
    """
    baru_path = os.path.join(BASE_DIR, "assets", "uploads", "upload_1795552388_baru.jpeg")
    if not os.path.exists(baru_path):
        pytest.skip("baru.jpeg not present in assets/uploads")

    crops_dir = str(tmp_path / "crops_baru")
    res = process_uploaded_document(baru_path, doc_id="test_baru_rel", crops_base_dir=crops_dir)

    assert res["signature"] == "dynamic"
    assert res["total_rows"] >= 32, f"Expected >= 32 cleanly separated rows on baru.jpeg, got {res['total_rows']}"

    # Every row must expose raw OCR text + per-field crops
    first_row = res["rows"][0]
    assert "raw_ocr_name" in first_row
    assert "raw_ocr_qty" in first_row
    assert "name_crop_url" in first_row
    assert "qty_crop_url" in first_row
    assert os.path.exists(os.path.join(crops_dir, "test_baru_rel", "name_01.jpg"))

    # Verify early rows match physical image quantities (Row 2=25, Row 3=162, Row 4=197, Row 5=44)
    qtys = [r["qty"] for r in res["rows"][:6]]
    assert 25 in qtys and 162 in qtys and 197 in qtys and 44 in qtys, f"Unexpected early Qtys: {qtys}"


def test_never_guess_qty_one_when_missing_or_unreadable():
    """Missing or non-numeric Qty must NEVER default to 1; it must set qty=None and QUARANTINE."""
    row_boxes_missing = [
        {"box": [200, 50, 220, 350], "text": "SARI ROTI TAWAR SPECIAL BAG", "conf": 0.94, "yc": 210, "xc": 200},
    ]
    parsed = parse_row_fields(row_boxes_missing, img_width=1000)
    assert parsed["qty"] is None, f"Must not guess qty=1 when Qty is missing, got {parsed['qty']}"
    assert parsed["status"] == "QUARANTINE"
    assert "qty" in parsed["note"].lower() or "tidak terbaca" in parsed["note"].lower()


def test_plu_and_name_cross_validation_quarantines_mismatch():
    """If PLU points to product A while text clearly says product B, flag mismatch QUARANTINE."""
    row_boxes_conflict = [
        {"box": [200, 10, 220, 80], "text": "183352", "conf": 0.95, "yc": 210, "xc": 45},
        {"box": [200, 100, 220, 420], "text": "SARI ROTI KASUR KEJU 180G BAG", "conf": 0.93, "yc": 210, "xc": 260},
        {"box": [200, 680, 220, 720], "text": "33", "conf": 0.95, "yc": 210, "xc": 700},
    ]
    parsed = parse_row_fields(row_boxes_conflict, img_width=1000)
    assert parsed["status"] == "QUARANTINE"
    assert "plu" in parsed["note"].lower() or "konsisten" in parsed["note"].lower()


def test_unmeasured_evaluation_is_honest_until_ground_truth_provided():
    """
    /api/evaluate and /api/benchmark MUST NOT return fake 0% CER or 100% exact match
    when an uploaded document has no ground-truth transcription.
    """
    test_id = "upload_honest_eval"
    rows = [
        {"id": 1, "plu": "007002", "name": "SARI ROTI ZPR CREAMY CKT 55G", "unit": "BAG", "qty": 12, "status": "CONFIRMED"},
        {"id": 2, "plu": "009812", "name": "SARI ROTI COKLAT KEJU 69G", "unit": "BAG", "qty": None, "status": "QUARANTINE", "note": "Qty tidak terbaca"},
    ]
    save_document({"doc_id": test_id, "name": "Honest Test", "filename": "honest.jpg", "image_path": "", "total_rows": 2, "total_qty": 12, "quarantined_count": 1}, rows)
    try:
        ev = client.get(f"/api/evaluate?doc_id={test_id}").json()
        assert ev["measured"] is False
        assert ev["cer"] is None
        assert "belum diukur" in ev["cer_display"].lower()

        bm = run_scientific_benchmark(test_id)
        assert bm["measured"] is False

        # Submit real ground truth (where row 1 qty=12, row 2 qty=45)
        gt_payload = {
            "rows": [
                {"id": 1, "plu": "007002", "name": "SARI ROTI ZPR CREAMY CKT 55G", "qty": 12},
                {"id": 2, "plu": "009812", "name": "SARI ROTI COKLAT KEJU 69G", "qty": 45},
            ]
        }
        res_gt = client.post(f"/api/documents/{test_id}/ground-truth", json=gt_payload)
        assert res_gt.status_code == 200

        ev_after = client.get(f"/api/evaluate?doc_id={test_id}").json()
        assert ev_after["measured"] is True
        # Row 2 qty was None vs GT 45 -> qty exact match = 0.5 (1 of 2), NOT 1.0!
        assert ev_after["exact_match_qty"] == 0.5
        assert ev_after["exact_match_plu"] == 1.0
    finally:
        delete_document(test_id)


def test_qc_workbench_ui_elements_present():
    """Verify QC Workbench shows side-by-side photo+table & row inspection per-field crops."""
    with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
        html = f.read()
    assert 'id="qcSplitTableContainer"' in html or 'id="qcRowInspectorPanel"' in html
    assert 'id="inspectRawOcrText"' in html
    assert 'id="inspectCatalogText"' in html
    assert 'id="inspectNameCropImg"' in html
    assert 'id="inspectQtyCropImg"' in html
    assert 'id="inspectReasonText"' in html
