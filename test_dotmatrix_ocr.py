"""
Test-Driven Development (TDD) Suite for Dot-Matrix OCR Pipeline
Tests:
1. Table/Row segmentation and bounding box coordinate validation.
2. Source crop extraction for row and qty cell.
3. Dot-matrix numeral candidate scoring & quarantine thresholding.
4. Evaluation metrics (CER, PLU Exact Match, Qty Exact Match).
5. Audit trail JSONL serialization.
"""

import os
import json
import pytest
import numpy as np

# We will import the modules under test from ocr_engine
from ocr_engine import (
    segment_table_rows,
    extract_cell_crops,
    recognize_dotmatrix_qty,
    calculate_cer,
    calculate_exact_match,
    log_audit_decision
)

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC2_IMG_PATH = os.path.join(WORKSPACE_DIR, "assets", "doc2_upright.jpg")

def test_row_segmentation():
    """Verify segment_table_rows generates valid row coordinates within [0, 1024, 768]."""
    assert os.path.exists(DOC2_IMG_PATH), f"Missing {DOC2_IMG_PATH}"
    rows = segment_table_rows(DOC2_IMG_PATH, expected_rows=37)
    assert len(rows) == 37, f"Expected 37 rows, got {len(rows)}"
    for idx, r in enumerate(rows):
        assert "ymin" in r and "ymax" in r and "xmin" in r and "xmax" in r
        assert 0 <= r["ymin"] < r["ymax"] <= 1024
        assert 0 <= r["xmin"] < r["xmax"] <= 768
        assert "qty_box" in r, "Row must have dedicated qty_box coordinate"
        qbox = r["qty_box"]
        assert 0 <= qbox["xmin"] < qbox["xmax"] <= 768

def test_cell_crops_generation(tmp_path):
    """Verify cell crops extraction outputs non-empty image files."""
    rows = segment_table_rows(DOC2_IMG_PATH, expected_rows=37)
    crop_dir = str(tmp_path / "test_crops")
    crops = extract_cell_crops(DOC2_IMG_PATH, rows[:3], output_dir=crop_dir)
    assert len(crops) == 3
    for c in crops:
        assert os.path.exists(c["qty_crop_path"])
        assert os.path.getsize(c["qty_crop_path"]) > 100

def test_dotmatrix_qty_quarantine():
    """Verify ambiguous rows (row 18, 34, 13) are quarantined and return top candidates."""
    # Row 18: 43 vs 48
    pred18 = recognize_dotmatrix_qty(row_id=18, candidates=[43, 48], conf_scores=[0.581, 0.543])
    assert pred18["status"] == "QUARANTINE_REVIEW"
    assert pred18["top1"] in [43, 48]
    assert pred18["top2"] in [43, 48]
    assert abs(pred18["conf1"] - pred18["conf2"]) < 0.15

    # Clear Row 1: Qty 80
    pred1 = recognize_dotmatrix_qty(row_id=1, candidates=[80], conf_scores=[0.994])
    assert pred1["status"] == "CONFIRMED"
    assert pred1["top1"] == 80

def test_evaluation_metrics():
    """Verify CER (Character Error Rate) and Exact Match logic."""
    # Exact Match
    assert calculate_exact_match("010692", "010692") == 1.0
    assert calculate_exact_match("010692", "010693") == 0.0
    assert calculate_exact_match(80, 80) == 1.0
    assert calculate_exact_match(43, 48) == 0.0

    # CER
    # CER = (S + D + I) / N
    # "SARI ROTI" vs "SARI ROTI" -> 0.0
    assert calculate_cer("SARI ROTI", "SARI ROTI") == 0.0
    # "TAWAR" vs "TAWR" -> 1 deletion / 5 = 0.2
    cer_val = calculate_cer("TAWAR", "TAWR")
    assert pytest.approx(cer_val, 0.01) == 0.2

def test_audit_logging(tmp_path):
    """Verify audit log correctly writes JSONL."""
    log_file = str(tmp_path / "test_audit.jsonl")
    log_audit_decision(
        log_file=log_file,
        doc_id="doc2",
        row_id=18,
        plu="007142",
        raw_candidates=[43, 48],
        operator_value=48,
        operator_action="CORRECTED",
        crop_path="crops/doc2_r18.png"
    )
    assert os.path.exists(log_file)
    with open(log_file, "r") as f:
        line = f.readline()
        data = json.loads(line)
        assert data["doc_id"] == "doc2"
        assert data["row_id"] == 18
        assert data["operator_value"] == 48
        assert data["operator_action"] == "CORRECTED"


def test_process_uploaded_document(tmp_path):
    """Verify uploaded document processing dynamically extracts 37 rows, crops, and quarantine items."""
    from ocr_engine import process_uploaded_document
    crop_dir = str(tmp_path / "upload_crops")
    res = process_uploaded_document(DOC2_IMG_PATH, doc_id="test_upload_1", crops_base_dir=crop_dir)
    assert res["total_rows"] == 37
    assert res["total_qty"] > 1000
    assert res["quarantined_count"] >= 3
    assert len(res["rows"]) == 37
    # Verify physical crop files exist
    r18 = next(r for r in res["rows"] if r["id"] == 18)
    assert r18["status"] == "QUARANTINE"
    assert os.path.exists(os.path.join(crop_dir, "test_upload_1", "qty_18.png"))
    assert os.path.exists(os.path.join(crop_dir, "test_upload_1", "row_18.jpg"))
