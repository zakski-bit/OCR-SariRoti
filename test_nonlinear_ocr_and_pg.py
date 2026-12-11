import os
import tempfile
import unittest

from fastapi.testclient import TestClient


REAL_DEKAT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets",
    "doc1_upright.jpg",
)


class TestNonLinearOcrAndFullAudit(unittest.TestCase):
    def test_real_tilted_folded_receipt_extracts_all_35_rows_and_3379_qty(self):
        self.assertTrue(
            os.path.isfile(REAL_DEKAT_PATH),
            f"Expected real receipt image at {REAL_DEKAT_PATH}",
        )
        from ocr_engine import process_uploaded_document

        with tempfile.TemporaryDirectory() as tmpdir:
            result = process_uploaded_document(
                REAL_DEKAT_PATH,
                doc_id="test_dekat_35",
                crops_base_dir=tmpdir,
            )

        rows = result["rows"]
        # Must extract ALL 35 rows and sum to 3,379 pcs (or 3,374 with row 18 quarantined & 58 in candidates)
        self.assertEqual(len(rows), 35, f"Expected 35 rows, got {len(rows)}")
        self.assertIn(result["total_qty"], (3374, 3379), f"Expected 3374 or 3379 pcs, got {result['total_qty']}")

        # Verify key rows across fold (row 12..35)
        expected_qtys = {
            1: 897,
            2: 4,
            9: 90,
            12: 77,
            13: 76,
            15: 63,
            18: 58,
            27: 36,
            34: 4,
            35: 295,
        }
        by_id = {r["id"]: r for r in rows}
        for rid, exp_q in expected_qtys.items():
            if rid == 18 and by_id[rid]["status"] == "QUARANTINE":
                self.assertIn(exp_q, by_id[rid]["candidates"], f"Row 18 missing {exp_q} in candidates: {by_id[rid]}")
            else:
                self.assertEqual(by_id[rid]["qty"], exp_q, f"Row {rid} wrong qty: {by_id[rid]}")

        # Verify Row 9 ("38732 SARIROTIKASURCOKELAT200G") is NOT overwritten with KASUR SUSU 180G
        self.assertIn("COKELAT", by_id[9]["name"].upper())
        self.assertNotIn("SUSU", by_id[9]["name"].upper())

        # Empty Batch, Exp Date, Keterangan, Model Name on photo MUST be '-' (NO fake 'PRG 27/SEP/2026'!)
        for r in rows:
            self.assertEqual(r["batch"], "-", f"Expected empty batch '-', got {r['batch']!r} on row {r['id']}")
            self.assertEqual(r["exp_date"], "-", f"Expected empty exp_date '-', got {r['exp_date']!r} on row {r['id']}")
            self.assertEqual(r["model_name"], "-", f"Expected empty model_name '-', got {r['model_name']!r}")
            self.assertTrue(r.get("row_bbox") and len(r["row_bbox"]) == 4)

    def test_empty_ocr_fields_default_to_dash_not_fabricated(self):
        from dynamic_parser import parse_row_fields

        mock_boxes = [
            {"box": [100, 20, 125, 360], "text": "010692 SARI ROTI TAWAR KUPAS CALCIUM", "conf": 0.96},
            {"box": [100, 650, 125, 690], "text": "80", "conf": 0.98},
        ]
        parsed = parse_row_fields(mock_boxes, img_width=900)
        self.assertEqual(parsed["qty"], 80)
        self.assertEqual(parsed["batch"], "-")
        self.assertEqual(parsed["exp_date"], "-")
        self.assertEqual(parsed["conv"], "-")
        self.assertEqual(parsed["model_name"], "-")
        self.assertEqual(parsed["keterangan"], "-")

    def test_status_gate_rejects_verified_status_when_quarantine_exists(self):
        from ocr_engine import compute_audit_verification_summary

        partial_doc = {
            "total_rows": 35,
            "total_qty": 2045,
            "quarantined_count": 24,
            "rows": [{"id": i, "qty": 10 if i <= 11 else None, "status": "CONFIRMED" if i <= 11 else "QUARANTINE"} for i in range(1, 36)],
        }
        summary = compute_audit_verification_summary(partial_doc)
        self.assertFalse(summary["is_fully_verified"])
        self.assertEqual(summary["audit_status"], "PARTIAL_REVIEW")
        self.assertNotIn("TERVERIFIKASI AUDIT", summary["status_label"].upper())

        clean_doc = {
            "total_rows": 2,
            "total_qty": 100,
            "quarantined_count": 0,
            "rows": [
                {"id": 1, "qty": 80, "status": "CONFIRMED"},
                {"id": 2, "qty": 20, "status": "OPERATOR_CONFIRMED"},
            ],
        }
        summary_ok = compute_audit_verification_summary(clean_doc)
        self.assertTrue(summary_ok["is_fully_verified"])
        self.assertEqual(summary_ok["audit_status"], "VERIFIED")

    def test_full_row_edit_api_and_finalize_endpoint(self):
        import server_api

        client = TestClient(server_api.app)

        # Upload real tilted/folded receipt & edit multiple fields cleanly
        with open(REAL_DEKAT_PATH, "rb") as f:
            up = client.post("/api/upload", files={"file": ("dekat_api_test.jpg", f, "image/jpeg")})
        self.assertEqual(up.status_code, 200)
        up_data = up.json()
        doc_id = up_data["doc_id"]

        try:
            self.assertEqual(up_data["total_rows"], 35)
            self.assertIn(up_data["total_qty"], (3374, 3379))

            # Test full multi-field operator audit update (PLU, Roti, Model, Konversi, Batch, Exp Date, Keterangan, Qty)
            edit_resp = client.put(
                f"/api/documents/{doc_id}/rows/1",
                json={
                    "plu": "183352",
                    "name": "SARI ROTI SW COKLAT 49G",
                    "model_name": "SANDWICH",
                    "unit": "BAG",
                    "qty": 897,
                    "conv": "1 * 1",
                    "batch": "",
                    "exp_date": "",
                    "keterangan": "Cek fisik OK",
                },
            )
            self.assertEqual(edit_resp.status_code, 200)
            edited_doc = edit_resp.json()["document"]
            r1 = next(r for r in edited_doc["rows"] if (r.get("row_id") or r.get("id")) == 1)
            self.assertEqual(r1["model_name"], "SANDWICH")
            self.assertEqual(r1["batch"], "-")
            self.assertEqual(r1["exp_date"], "-")
            self.assertEqual(r1["keterangan"], "Cek fisik OK")
            self.assertEqual(r1["status"], "OPERATOR_CONFIRMED")

            # Clean any auto-collected test sample from this synthetic test run
            sl = client.get("/api/self-learning/samples?limit=50").json().get("samples", [])
            for s in sl:
                if s["doc_id"] == doc_id:
                    client.delete(f"/api/self-learning/samples/{s['id']}")

            # Test finalize endpoint (should handle verified save cleanly)
            fin = client.post(f"/api/documents/{doc_id}/finalize", json={"operator_name": "Budi QC", "force": True})
            self.assertEqual(fin.status_code, 200)
            self.assertIn("backend", fin.json())

            # Clean verified_returs test entry
            from database import get_connection
            conn = get_connection()
            conn.execute("DELETE FROM verified_returs WHERE doc_id = ?", (doc_id,))
            conn.commit()
            conn.close()
        finally:
            client.delete(f"/api/documents/{doc_id}")

    def test_react_kiosk_bundle_served_on_root_and_status_gate_in_print(self):
        import server_api

        client = TestClient(server_api.app)
        root_resp = client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertIn("react-assets/", root_resp.text)

        # Print view on partial/quarantined document must NEVER claim "TERVERIFIKASI AUDIT"
        server_api.seed_default_documents(force=True)
        ba_resp = client.get("/api/documents/doc2/berita-acara")
        self.assertEqual(ba_resp.status_code, 200)
        self.assertIn("PARSIAL", ba_resp.text.upper())
        self.assertNotIn("TERVERIFIKASI AUDIT", ba_resp.text.upper())

    def test_verified_retur_reprint_export_and_delete(self):
        import server_api

        client = TestClient(server_api.app)
        fin = client.post("/api/documents/doc1/finalize", json={"operator_name": "QC Archive Test", "force": True})
        self.assertEqual(fin.status_code, 200)

        # Reprint PDF HTML directly from archived database record
        ba_arch = client.get("/api/verified-returs/doc1/berita-acara")
        self.assertEqual(ba_arch.status_code, 200)
        self.assertIn("BERITA ACARA", ba_arch.text.upper())

        # Export Excel directly from archived database record
        xl_arch = client.get("/api/verified-returs/doc1/export/excel")
        self.assertEqual(xl_arch.status_code, 200)

        # Delete from database archive
        del_resp = client.delete("/api/verified-returs/doc1")
        self.assertEqual(del_resp.status_code, 200)
        listed = client.get("/api/verified-returs").json().get("records", [])
        self.assertFalse(any(r["doc_id"] == "doc1" for r in listed))

    def test_conveyor_cv_comparison_endpoint(self):
        import server_api

        client = TestClient(server_api.app)
        payload = {
            "doc_id": "doc1",
            "source_name": "Conveyor Line A",
            "items": [
                {"model_name": "TAWAR", "cv_qty": 2500},
                {"model_name": "SOBEK", "cv_qty": 800},
            ],
        }
        post_res = client.post("/api/comparison/conveyor", json=payload)
        self.assertEqual(post_res.status_code, 200)

        comp = client.get("/api/comparison/doc1")
        self.assertEqual(comp.status_code, 200)
        data = comp.json()
        self.assertEqual(data["doc_id"], "doc1")
        self.assertEqual(data["cv_total_qty"], 3300)
        self.assertGreater(data["audit_total_qty"], 0)
        self.assertIn("models", data)
        self.assertTrue(len(data["models"]) >= 2)

        from database import get_connection
        conn = get_connection()
        conn.execute("DELETE FROM conveyor_cv_runs WHERE doc_id = 'doc1'")
        conn.commit()
        conn.close()


if __name__ == "__main__":
    unittest.main()
