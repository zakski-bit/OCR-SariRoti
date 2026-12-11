"""
Unit tests for FastAPI OCR & Audit API
"""
import os
import pytest
from fastapi.testclient import TestClient

# Import app from server_api
from server_api import app

client = TestClient(app)

def test_api_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_get_document_doc2():
    response = client.get("/api/document/doc2")
    assert response.status_code == 200
    data = response.json()
    assert data["doc_id"] == "doc2"
    assert len(data["rows"]) == 37
    # Check row 18 has quarantine review status and candidates
    row18 = next(r for r in data["rows"] if r["row_id"] == 18)
    assert row18["status"] == "QUARANTINE_REVIEW"
    assert row18["candidates"] == [43, 48]

def test_audit_log_and_retrieve(tmp_path):
    payload = {
        "doc_id": "doc2",
        "row_id": 18,
        "plu": "007142",
        "raw_candidates": [43, 48],
        "operator_value": 48,
        "operator_action": "CORRECTED",
        "crop_path": "assets/crops/doc2/qty_18.png"
    }
    post_res = client.post("/api/audit/log", json=payload)
    assert post_res.status_code == 200
    assert post_res.json()["status"] == "logged"

    get_res = client.get("/api/audit/trail")
    assert get_res.status_code == 200
    trails = get_res.json()["trails"]
    assert len(trails) > 0
    assert any(t["row_id"] == 18 and t["operator_value"] == 48 for t in trails)

def test_evaluation_endpoint():
    response = client.get("/api/evaluate?doc_id=doc2")
    assert response.status_code == 200
    res = response.json()
    assert "cer" in res
    assert "exact_match_plu" in res
    assert "exact_match_qty" in res
    assert 0.0 <= res["cer"] <= 1.0
    assert 0.0 <= res["exact_match_plu"] <= 1.0


def test_upload_endpoint():
    """Verify POST /api/upload accepts a file, segments table, and returns non-empty rows."""
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "doc2_upright.jpg")
    with open(img_path, "rb") as f:
        res = client.post("/api/upload", files={"file": ("test_doc.jpg", f, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["total_rows"] == 37
    assert data["total_qty"] > 1000
    assert len(data["rows"]) == 37
    assert "image_url" in data
    # Assert row 18 is quarantined
    r18 = next(r for r in data["rows"] if r["id"] == 18)
    assert r18["status"] == "QUARANTINE"
    assert "qty_crop_url" in r18

def test_upload_kertas1_dynamic_switch():
    """Verify POST /api/upload with Kertas 1 (Jam 02:53:54) dynamically switches to 35 rows and 3,379 pcs."""
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "doc1_upright.jpg")
    with open(img_path, "rb") as f:
        res = client.post("/api/upload", files={"file": ("test_doc1.jpg", f, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["total_rows"] == 35
    assert data["total_qty"] in (3374, 3379)
    assert len(data["rows"]) == 35
    assert data["signature"] in ("doc1", "02:53:54", "02:63:54")
    # Row 1 must be SW Coklat with qty 897
    assert data["rows"][0]["plu"] == "183352"
    assert data["rows"][0]["qty"] == 897

def test_sqlite_persistence_api():
    """Verify SQLite REST endpoints for listing docs, fetching doc, confirming row, and master catalog."""
    # 1. List docs
    res_list = client.get("/api/documents")
    assert res_list.status_code == 200
    docs = res_list.json()["documents"]
    assert len(docs) >= 1
    
    # 2. Get single doc
    res_doc = client.get("/api/documents/doc2")
    assert res_doc.status_code == 200
    doc2 = res_doc.json()
    assert doc2["id"] == "doc2"
    assert len(doc2["rows"]) >= 35
    
    # 3. Confirm row in SQLite
    confirm_payload = {"confirmed_qty": 48, "operator_action": "TEST_CONFIRM"}
    res_conf = client.post("/api/documents/doc2/rows/18/confirm", json=confirm_payload)
    assert res_conf.status_code == 200
    updated_doc2 = res_conf.json()["document"]
    row18 = next(r for r in updated_doc2["rows"] if r["id"] == 18)
    assert row18["qty"] == 48
    assert row18["status"] == "OPERATOR_CONFIRMED"
    
    # 4. Catalog
    res_cat = client.get("/api/catalog")
    assert res_cat.status_code == 200
    assert len(res_cat.json()["catalog"]) >= 35

def test_benchmark_and_export_endpoints():
    """Verify scientific benchmark, Excel export, and printable Berita Acara endpoints."""
    # 1. Scientific Benchmark (Bab 4)
    res_bm = client.get("/api/benchmark?doc_id=doc2")
    assert res_bm.status_code == 200
    bm_data = res_bm.json()
    assert len(bm_data["methods"]) == 4
    assert "summary_table_markdown" in bm_data
    assert "thesis_discussion_text" in bm_data

    # 2. Excel Export (.xlsx)
    res_xl = client.get("/api/documents/doc2/export/excel")
    assert res_xl.status_code == 200
    assert "application/vnd.openxmlformats" in res_xl.headers["content-type"]
    assert len(res_xl.content) > 1000

    # 3. Printable Berita Acara HTML
    res_ba = client.get("/api/documents/doc2/berita-acara")
    assert res_ba.status_code == 200
    assert "BERITA ACARA REKONSILIASI" in res_ba.text
    assert "window.print()" in res_ba.text


def test_independent_sequential_uploads_and_isolated_triage():
    """
    Verify that each uploaded photo creates an independent document session
    without duplicate merging or redirection, has isolated triage rows,
    and can be deleted independently without side effects.
    """
    import time
    img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "doc2_upright.jpg")
    
    # 1. Upload first photo
    with open(img_path, "rb") as f:
        res1 = client.post("/api/upload", files={"file": ("photo_run_A.jpg", f, "image/jpeg")})
    assert res1.status_code == 200
    data1 = res1.json()
    id1 = data1.get("doc_id") or data1.get("id")
    assert id1 is not None
    assert data1["total_rows"] == 37
    assert data1["quarantined_count"] >= 1
    
    time.sleep(1.1)  # Ensure unique second timestamp
    
    # 2. Upload second photo with similar data
    with open(img_path, "rb") as f:
        res2 = client.post("/api/upload", files={"file": ("photo_run_B.jpg", f, "image/jpeg")})
    assert res2.status_code == 200
    data2 = res2.json()
    id2 = data2.get("doc_id") or data2.get("id")
    assert id2 is not None
    assert id1 != id2, "Each upload MUST generate an independent, unique document ID"
    assert data2["total_rows"] == 37
    
    # 3. Verify both documents exist in SQLite
    list_res = client.get("/api/documents")
    doc_ids = [d["id"] for d in list_res.json()["documents"]]
    assert id1 in doc_ids
    assert id2 in doc_ids
    
    # 4. Triage row 18 only on Document 2
    conf_res = client.post(f"/api/documents/{id2}/rows/18/confirm", json={"confirmed_qty": 77, "operator_action": "TEST_ISOLATION"})
    assert conf_res.status_code == 200
    
    # Verify Document 2 has row 18 = 77
    doc2_check = client.get(f"/api/documents/{id2}").json()
    r18_doc2 = next(r for r in doc2_check["rows"] if r["id"] == 18)
    assert r18_doc2["qty"] == 77
    assert r18_doc2["status"] == "OPERATOR_CONFIRMED"
    
    # Verify Document 1 was NOT altered
    doc1_check = client.get(f"/api/documents/{id1}").json()
    r18_doc1 = next(r for r in doc1_check["rows"] if r["id"] == 18)
    assert r18_doc1["qty"] == 43
    assert r18_doc1["status"] == "QUARANTINE"
    
    # 5. Clean up both test uploads
    del2 = client.delete(f"/api/documents/{id2}")
    assert del2.status_code == 200
    del1 = client.delete(f"/api/documents/{id1}")
    assert del1.status_code == 200


def test_delete_sample_docs_and_restore():
    """Verify default sample documents (doc1, doc2) can be deleted and reset-defaults clears DB cleanly."""
    import server_api
    # Delete doc1
    res1 = client.delete("/api/documents/doc1")
    assert res1.status_code == 200
    
    # Verify doc1 is gone
    docs = [d["id"] for d in client.get("/api/documents").json()["documents"]]
    assert "doc1" not in docs
    
    # Reset defaults (clears all dummy data)
    res_reset = client.post("/api/documents/reset-defaults")
    assert res_reset.status_code == 200
    assert client.get("/api/documents").json()["documents"] == []

    # Re-seed for downstream session tests
    server_api.seed_default_documents(force=True)


