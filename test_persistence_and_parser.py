"""
Test suite for SQLite Database Persistence, Master Catalog Fuzzy Matcher,
and Dynamic Spatial Row Parser.
Following Test-Driven Development (TDD).
"""

import os
import json
import pytest
import sqlite3

from database import (
    init_db,
    save_document,
    get_all_documents,
    get_document_by_id,
    delete_document,
    update_row_confirmation,
    get_master_catalog
)

from catalog_matcher import (
    match_product_catalog,
    calculate_similarity
)

from dynamic_parser import (
    cluster_ocr_boxes_to_rows,
    parse_row_fields
)


def test_db_initialization(tmp_path):
    """Verify SQLite database creates all required tables and seeds master catalog."""
    db_file = str(tmp_path / "test_retur.db")
    init_db(db_file)
    
    assert os.path.exists(db_file)
    
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    
    # Check tables exist
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]
    assert "documents" in tables
    assert "document_rows" in tables
    assert "master_catalog" in tables
    assert "audit_trail" in tables
    
    # Check master catalog seeded with items
    cursor.execute("SELECT COUNT(*) FROM master_catalog")
    count = cursor.fetchone()[0]
    assert count >= 35
    
    conn.close()


def test_db_document_crud(tmp_path):
    """Verify saving a document, retrieving it, confirming a row, and deleting it."""
    db_file = str(tmp_path / "test_retur_crud.db")
    init_db(db_file)
    
    sample_doc = {
        "doc_id": "test_doc_01",
        "name": "Kertas Uji Coba",
        "filename": "uji_coba.jpg",
        "image_path": "assets/uploads/uji_coba.jpg",
        "signature": "02:53:54",
        "total_rows": 2,
        "total_qty": 901,
        "quarantined_count": 1
    }
    
    sample_rows = [
        {
            "row_id": 1,
            "plu": "183352",
            "name": "SARI ROTI SW COKLAT 49G",
            "unit": "BAG",
            "qty": 897,
            "conv": "1 * 1",
            "batch": "PRG 27/SEP/2026",
            "conf": "99.0%",
            "status": "CONFIRMED",
            "candidates": [897],
            "confs": [0.99],
            "note": "Terbaca tegas",
            "qty_crop_url": "assets/crops/test_doc_01/qty_01.png",
            "row_crop_url": "assets/crops/test_doc_01/row_01.jpg"
        },
        {
            "row_id": 2,
            "plu": "007142",
            "name": "SARI ROTI TAWAR GANDUMKUPAS200G",
            "unit": "BAG",
            "qty": 4,
            "conv": "1 * 1",
            "batch": "PRG 27/SEP/2026",
            "conf": "58.1%",
            "status": "QUARANTINE",
            "candidates": [4, 9],
            "confs": [0.58, 0.54],
            "note": "Margin tipis 4 vs 9",
            "qty_crop_url": "assets/crops/test_doc_01/qty_02.png",
            "row_crop_url": "assets/crops/test_doc_01/row_02.jpg"
        }
    ]
    
    # 1. Create
    save_document(sample_doc, sample_rows, db_path=db_file)
    
    # 2. Read All
    docs = get_all_documents(db_path=db_file)
    assert len(docs) >= 1
    assert any(d["id"] == "test_doc_01" for d in docs)
    
    # 3. Read Single
    doc = get_document_by_id("test_doc_01", db_path=db_file)
    assert doc is not None
    assert doc["id"] == "test_doc_01"
    assert len(doc["rows"]) == 2
    assert doc["rows"][1]["status"] == "QUARANTINE"
    
    # 4. Update Row confirmation
    update_row_confirmation("test_doc_01", row_id=2, confirmed_qty=4, operator_action="CONFIRMED_BY_OPERATOR", db_path=db_file)
    doc_updated = get_document_by_id("test_doc_01", db_path=db_file)
    row2 = next(r for r in doc_updated["rows"] if r["id"] == 2)
    assert row2["status"] == "OPERATOR_CONFIRMED"
    assert row2["qty"] == 4
    
    # 5. Delete
    delete_document("test_doc_01", db_path=db_file)
    doc_deleted = get_document_by_id("test_doc_01", db_path=db_file)
    assert doc_deleted is None


def test_fuzzy_catalog_matcher():
    """Verify fuzzy matcher handles noisy dot-matrix character strings."""
    # Exact PLU match
    m1 = match_product_catalog(raw_text="SARI ROTI SW COKLAT", plu_candidate="183352")
    assert m1["plu"] == "183352"
    assert "COKLAT" in m1["name"]
    assert m1["match_type"] == "EXACT_PLU"
    
    # Dot-matrix character error: "SAR1 ROT1 SW COK1AT 49G" without PLU
    m2 = match_product_catalog(raw_text="SAR1 ROT1 SW COK1AT 49G", plu_candidate=None)
    assert m2["plu"] == "183352"
    assert m2["name"] == "SARI ROTI SW COKLAT 49G"
    assert m2["confidence"] >= 0.70
    
    # Another item: "TAWAR DOUBLE SOFT"
    m3 = match_product_catalog(raw_text="SARI ROTI TAWAR DOUBLE S0FT 360G", plu_candidate="500492")
    assert m3["plu"] == "500492"
    assert "DOUBLE SOFT" in m3["name"]


def test_dynamic_row_clustering():
    """Verify OCR boxes with similar y-coordinates are clustered into rows."""
    ocr_boxes = [
        # Row 1 (y around 250)
        {"box": [248, 20, 265, 80], "text": "183352", "conf": 0.99},
        {"box": [250, 90, 268, 350], "text": "SARI ROTI SW COKLAT 49G", "conf": 0.98},
        {"box": [249, 450, 266, 490], "text": "897", "conf": 0.97},
        
        # Row 2 (y around 275)
        {"box": [273, 20, 290, 80], "text": "500492", "conf": 0.99},
        {"box": [274, 90, 292, 380], "text": "SARI ROTI TAWAR DOUBLE SOFT360G", "conf": 0.98},
        {"box": [275, 450, 291, 480], "text": "4", "conf": 0.99},
    ]
    
    clustered_rows = cluster_ocr_boxes_to_rows(ocr_boxes, row_height_threshold=12)
    assert len(clustered_rows) == 2
    
    # Parse row 1 fields
    row1_fields = parse_row_fields(clustered_rows[0], img_width=768)
    assert row1_fields["plu"] == "183352"
    assert "COKLAT" in row1_fields["name"]
    assert row1_fields["qty"] == 897
    
    # Parse row 2 fields
    row2_fields = parse_row_fields(clustered_rows[1], img_width=768)
    assert row2_fields["plu"] == "500492"
    assert "DOUBLE SOFT" in row2_fields["name"]
    assert row2_fields["qty"] == 4


def test_structured_table_isolates_single_row_qty_when_dbnet_glues_column():
    """
    Regression test: when RapidOCR merges multiple vertical Qty numbers into one
    tall column box (e.g. h=155px across 8 rows), extract_structured_table_rows
    MUST NOT assign that tall box as a single-row qty_bbox or propagate 100px
    tall boxes to neighbors. Every row's row_bbox & qty_bbox must fit 1 row.
    """
    from dynamic_parser import extract_structured_table_rows

    boxes = [
        {"box": [120, 620, 140, 660], "text": "QTY", "conf": 0.99},
        {"box": [120, 700, 140, 780], "text": "KONVERSI", "conf": 0.99},
        {"box": [200, 100, 217, 360], "text": "SARI ROTI TAWAR KUPAS CALCIUM", "conf": 0.95},
        {"box": [200, 628, 217, 650], "text": "25", "conf": 0.98},
        {"box": [200, 710, 217, 750], "text": "1 * 1", "conf": 0.95},
        {"box": [218, 100, 235, 360], "text": "SARI ROTI TAWAR SPECIAL", "conf": 0.95},
        {"box": [218, 628, 235, 650], "text": "24", "conf": 0.98},
        {"box": [218, 710, 235, 750], "text": "1 * 1", "conf": 0.95},
        # Rows 3..6: 4 rows whose Qty values were glued vertically into one h=72px blob!
        {"box": [236, 100, 253, 360], "text": "SARI ROTI SOBEK DUO COKELAT114G", "conf": 0.95},
        {"box": [236, 710, 253, 750], "text": "1 * 1", "conf": 0.95},
        {"box": [254, 100, 271, 360], "text": "SARI ROTI SOBEK DUO CKTKEJU107G", "conf": 0.95},
        {"box": [254, 710, 271, 750], "text": "1 * 1", "conf": 0.95},
        {"box": [272, 100, 289, 360], "text": "SARI ROTI SW ZUPERCRM CHOCO 45G", "conf": 0.95},
        {"box": [272, 710, 289, 750], "text": "1 * 1", "conf": 0.95},
        {"box": [290, 100, 307, 360], "text": "SARI ROTI SW CHOCO BLAST 45G", "conf": 0.95},
        {"box": [290, 710, 307, 750], "text": "1 * 1", "conf": 0.95},
        # Glued multi-row vertical Qty blob spanning y=236..307 (h=71px) at x=628..652
        {"box": [236, 628, 307, 652], "text": "58271533", "conf": 0.80},
    ]

    parsed = extract_structured_table_rows(boxes, img_width=1080, img_height=1920)
    assert len(parsed) == 6
    for idx, row in enumerate(parsed):
        rb = row["row_bbox"]
        qb = row["qty_bbox"]
        assert rb is not None and (rb[2] - rb[0]) <= 26.0, f"Row {idx+1} row_bbox too tall: {rb}"
        assert qb is not None and (qb[2] - qb[0]) <= 26.0, f"Row {idx+1} qty_bbox too tall: {qb}"
        # Interpolated Qty box for rows 3..6 must stay centered on each product row and cover x=628..652
        if idx >= 2:
            assert qb[1] <= 632.0 and qb[3] >= 648.0, f"Row {idx+1} qty_bbox missed glued X band: {qb}"
            row_yc = 0.5 * (rb[0] + rb[2])
            qty_yc = 0.5 * (qb[0] + qb[2])
            assert abs(qty_yc - row_yc) <= 8.0, f"Row {idx+1} qty_bbox misaligned vertically: row={row_yc} qty={qty_yc}"


def test_unique_5digit_plu_suffix_resolves_catalog_ambiguity():
    """A unique clipped PLU suffix disambiguates the name, but the written PLU is never rewritten."""
    from catalog_matcher import match_product_catalog
    from dynamic_parser import parse_row_fields

    # '83352' uniquely identifies '183352 SARI ROTI SW COKLAT 49G' in INITIAL_CATALOG_SEED
    cat = match_product_catalog("SARI ROTI COKLAT 49G", plu_candidate="83352")
    assert cat["plu"] == "183352"
    assert not cat["ambiguous_catalog"], f"Unique PLU suffix should resolve ambiguity: {cat}"

    boxes = [
        {"box": [100, 20, 120, 320], "text": "83352 SARI ROTI COKLAT 49G", "conf": 0.96},
        {"box": [100, 620, 120, 665], "text": "162", "conf": 0.96},
        {"box": [100, 710, 120, 760], "text": "1 * 1", "conf": 0.96},
    ]
    parsed = parse_row_fields(boxes, img_width=900)
    # PLU is display-only: kept exactly as scanned, never replaced by the catalog value.
    assert parsed["plu"] == "83352"
    assert parsed["name"] == "SARI ROTI SW COKLAT 49G"
    assert parsed["status"] == "CONFIRMED", f"Expected CONFIRMED when unique suffix PLU + clean Qty: {parsed}"


def test_model_and_gram_identify_sku_while_plu_stays_raw():
    """SKU identity = model name + gram. PLU is display-only and never overwritten."""
    from catalog_matcher import match_product_catalog

    # Model name alone still resolves to the single SKU that carries that model.
    cat = match_product_catalog("SARI ROTI SW COKLAT", plu_candidate="498")
    assert cat["accepted"], cat
    assert cat["name"] == "SARI ROTI SW COKLAT 49G", cat

    # A wrong gram still resolves to the single SKU carrying that model: the gram
    # is a qualifier, not a blocker.
    wrong_gram = match_product_catalog("SARI ROTI SW COKLAT 40G", plu_candidate="498")
    assert wrong_gram["accepted"], wrong_gram
    assert wrong_gram["name"] == "SARI ROTI SW COKLAT 49G"


# ---------------------------------------------------------------------------
# Katalog = saran, bukan penimpa: hasil baca mentah selalu jadi nilai utama
# ---------------------------------------------------------------------------

def _row(text, qty="30", plu_box=None):
    from dynamic_parser import parse_row_fields
    boxes = [
        {"box": [100, 20, 120, 420], "text": text, "conf": 0.96},
        {"box": [100, 620, 120, 665], "text": qty, "conf": 0.96},
        {"box": [100, 710, 120, 760], "text": "1 * 1", "conf": 0.96},
    ]
    return parse_row_fields(boxes, img_width=900)


def test_written_name_not_overwritten_by_weak_catalog_match():
    row = _row("34567 SARI ROTI BANTAL 50G, BAG")
    assert "BANTAL" in row["name"].upper(), row
    assert row["plu"] == "34567", row
    assert row["status"] != "CONFIRMED", row
    assert row.get("catalog_suggestion") is not None


def test_unknown_sku_stays_raw():
    row = _row("99999 SARI ROTI DURIAN 33G, BAG")
    assert "DURIAN" in row["name"].upper(), row
    assert row["plu"] == "99999", row
    assert row["status"] != "CONFIRMED", row


def test_exact_plu_any_length():
    from catalog_matcher import match_product_catalog
    cat = [
        {"plu": "12395", "name": "SARI ROTI SW COKLAT 49G", "unit": "BAG", "standard_conv": "1 * 1"},
        {"plu": "183352", "name": "SARI ROTI SW COKLAT 49G LAMA", "unit": "BAG", "standard_conv": "1 * 1"},
    ]
    assert match_product_catalog("", plu_candidate="12395", catalog=cat)["match_type"] == "EXACT_PLU"
    assert match_product_catalog("", plu_candidate="012395", catalog=cat)["plu"] == "12395"
    # clipped suffix is NOT an exact hit
    assert match_product_catalog("", plu_candidate="83352", catalog=cat)["match_type"] != "EXACT_PLU"


def test_clean_printed_name_still_resolves():
    row = _row("183352 SARI ROTI SW COKLAT 49G")
    assert row["plu"] == "183352", row
    assert row["name"].upper().startswith("SARI ROTI SW COKLAT 49G"), row
