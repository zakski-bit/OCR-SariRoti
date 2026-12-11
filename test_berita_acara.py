import base64
import io
import os
import tempfile

import cv2
import numpy as np
import openpyxl
from fastapi.testclient import TestClient

import database
import form4t_metadata
import report_exporter
import server_api


def _make_sample_sig_data_url() -> str:
    canvas = np.full((80, 200, 3), 255, dtype=np.uint8)
    cv2.line(canvas, (20, 55), (85, 25), (20, 25, 35), 3)
    cv2.line(canvas, (85, 25), (145, 60), (20, 25, 35), 3)
    cv2.line(canvas, (145, 60), (180, 35), (20, 25, 35), 2)
    ok, buf = cv2.imencode(".png", canvas)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def test_extract_header_and_footer_metadata_from_ocr_boxes():
    # Simulated Form 4T sheet 900x1400 with header block, table, and bottom TTD
    img = np.full((1400, 900, 3), 255, dtype=np.uint8)

    # Table ruled border + empty third signature box (left & middle have drawn ink, right is blank)
    cv2.rectangle(img, (40, 1140), (860, 1340), (80, 80, 80), 2)
    cv2.line(img, (310, 1140), (310, 1340), (80, 80, 80), 2)
    cv2.line(img, (585, 1140), (585, 1340), (80, 80, 80), 2)

    # Draw ink signature inside "Dibuat" (left col) and "Disetujui" (middle col)
    cv2.polylines(
        img,
        [np.array([[75, 1265], [115, 1215], [160, 1260], [220, 1220], [260, 1255]], dtype=np.int32)],
        isClosed=False,
        color=(20, 20, 30),
        thickness=3,
    )
    cv2.polylines(
        img,
        [np.array([[360, 1250], [410, 1205], [470, 1260], [520, 1230]], dtype=np.int32)],
        isClosed=False,
        color=(25, 25, 40),
        thickness=3,
    )

    ocr_boxes = [
        # Header metadata block (above table_ymax=260)
        {"box": [40, 480, 62, 600], "text": "NOMOR TPP", "conf": 0.96},
        {"box": [40, 610, 62, 790], "text": ": TPP-2026-0041", "conf": 0.95},
        {"box": [68, 480, 90, 600], "text": "NAMA WH", "conf": 0.95},
        {"box": [68, 610, 90, 800], "text": ": WH CIKARANG 01", "conf": 0.94},
        {"box": [96, 480, 118, 600], "text": "TGL. RETUR", "conf": 0.95},
        {"box": [96, 610, 118, 760], "text": ": 27/11/2026", "conf": 0.96},
        {"box": [124, 480, 146, 600], "text": "TELEPON", "conf": 0.95},
        {"box": [124, 610, 146, 760], "text": ": 021-8983321", "conf": 0.93},
        {"box": [152, 480, 174, 600], "text": "Jam Cetak", "conf": 0.95},
        {"box": [152, 610, 174, 730], "text": ": 11:11:50", "conf": 0.97},
        # Table header & body
        {"box": [260, 50, 285, 160], "text": "NAMA BARANG", "conf": 0.99},
        {"box": [260, 520, 285, 575], "text": "QTY", "conf": 0.99},
        {"box": [300, 50, 325, 380], "text": "183352 SARI ROTI SW COKLAT 49G", "conf": 0.98},
        {"box": [300, 525, 325, 570], "text": "897", "conf": 0.98},
        # Footer location/date & 3 signature columns
        {"box": [1100, 55, 1125, 420], "text": "Cikarang, Kamis 27 November 2026", "conf": 0.92},
        {"box": [1148, 120, 1170, 230], "text": "Dibuat Oleh", "conf": 0.95},
        {"box": [1148, 395, 1170, 515], "text": "Disetujui Oleh", "conf": 0.95},
        {"box": [1148, 665, 1170, 785], "text": "Diterima Oleh", "conf": 0.95},
        {"box": [1305, 110, 1328, 240], "text": "( Budi Santoso )", "conf": 0.91},
        {"box": [1305, 385, 1328, 520], "text": "( Rina Wijaya )", "conf": 0.90},
    ]

    meta = form4t_metadata.extract_berita_acara_metadata(img, ocr_boxes, table_top_y=255.0, table_bottom_y=1050.0)
    assert meta["nomor_tpp"] == "TPP-2026-0041"
    assert meta["nama_wh"] == "WH CIKARANG 01"
    assert meta["tgl_retur"] == "27/11/2026"
    assert meta["telepon"] == "021-8983321"
    assert meta["jam_cetak"] == "11:11:50"
    assert meta["tempat"] == "Cikarang"
    assert meta["hari"] == "Kamis"
    assert "27 November 2026" in meta["tanggal_ttd"]

    sigs = meta["signatures"]
    assert sigs["dibuat"]["name"] == "Budi Santoso"
    assert sigs["disetujui"]["name"] == "Rina Wijaya"
    assert sigs["dibuat"]["image_data"].startswith("data:image/png;base64,")
    assert sigs["disetujui"]["image_data"].startswith("data:image/png;base64,")
    # Blank third box should NOT hallucinate a signature crop from table grid lines
    assert sigs["diterima"]["image_data"] == ""


def test_empty_colon_noise_is_ignored():
    img = np.full((800, 900, 3), 255, dtype=np.uint8)
    ocr_boxes = [
        {"box": [40, 480, 62, 600], "text": "NOMOR TPP", "conf": 0.95},
        {"box": [40, 610, 62, 640], "text": ":", "conf": 0.95},
        {"box": [68, 480, 90, 600], "text": "TGL. RETUR", "conf": 0.95},
        {"box": [68, 610, 90, 645], "text": "!", "conf": 0.90},
        {"box": [96, 480, 118, 600], "text": "TELEPON", "conf": 0.95},
        {"box": [96, 610, 118, 660], "text": "!  :", "conf": 0.90},
        {"box": [124, 480, 146, 600], "text": "Jam Cetak", "conf": 0.95},
        {"box": [124, 610, 146, 730], "text": ": 02:53:54", "conf": 0.97},
        {"box": [240, 50, 265, 160], "text": "NAMA BARANG", "conf": 0.99},
    ]
    meta = form4t_metadata.extract_berita_acara_metadata(img, ocr_boxes, table_top_y=235.0, table_bottom_y=650.0)
    assert meta["nomor_tpp"] == ""
    assert meta["tgl_retur"] == ""
    assert meta["telepon"] == ""
    assert meta["jam_cetak"] == "02:53:54"


def test_berita_acara_db_api_print_and_excel_roundtrip(tmp_path):
    db_file = str(tmp_path / "test_ba.db")
    orig_db_path = database.DEFAULT_DB_PATH
    database.DEFAULT_DB_PATH = db_file
    try:
        database.init_db(db_file)
        database.save_document(
            doc_meta={
                "doc_id": "doc_ba_test",
                "name": "Scan Test BA",
                "filename": "form4t.jpg",
                "image_path": "",
                "signature": "11:11:50",
                "total_rows": 1,
                "total_qty": 45,
                "quarantined_count": 0,
                "berita_acara": {
                    "nomor_tpp": "TPP-001",
                    "nama_wh": "WH BEKASI",
                    "tgl_retur": "27/11/2026",
                    "telepon": "021-5551234",
                    "jam_cetak": "11:11:50",
                    "tempat": "Bekasi",
                    "hari": "Kamis",
                    "tanggal_ttd": "27/11/2026",
                    "signatures": {
                        "dibuat": {"label": "Dibuat Oleh", "role": "Operator", "name": "Andi", "image_data": ""},
                        "disetujui": {"label": "Disetujui Oleh", "role": "Supervisor", "name": "Sari", "image_data": ""},
                        "diterima": {"label": "Diterima Oleh", "role": "Logistik", "name": "Joko", "image_data": ""},
                    },
                },
            },
            rows=[
                {
                    "id": 1,
                    "plu": "183352",
                    "name": "SARI ROTI SW COKLAT 49G",
                    "unit": "BAG",
                    "qty": 45,
                    "conv": "1 * 1",
                    "status": "CONFIRMED",
                }
            ],
            db_path=db_file,
        )

        client = TestClient(server_api.app)
        sig_png = _make_sample_sig_data_url()
        update_payload = {
            "nomor_tpp": "TPP-9988",
            "nama_wh": "WH CIKARANG TIMUR",
            "tgl_retur": "28/11/2026",
            "telepon": "021-7778889",
            "jam_cetak": "14:22:10",
            "tempat": "Cikarang",
            "hari": "Jumat",
            "tanggal_ttd": "28 November 2026",
            "signatures": {
                "dibuat": {"label": "Dibuat Oleh", "role": "Operator Gudang", "name": "Dedi", "image_data": sig_png},
                "disetujui": {"label": "Disetujui Oleh", "role": "Kepala Gudang", "name": "Hendra", "image_data": ""},
                "diterima": {"label": "Diterima Oleh", "role": "QC Penerima", "name": "Lia", "image_data": sig_png},
            },
        }
        resp = client.put("/api/documents/doc_ba_test/berita-acara", json=update_payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["document"]["berita_acara"]["nomor_tpp"] == "TPP-9988"
        assert body["document"]["berita_acara"]["signatures"]["dibuat"]["name"] == "Dedi"
        assert body["document"]["berita_acara"]["signatures"]["diterima"]["image_data"] == sig_png

        # Printable Berita Acara HTML must reflect all fields & signature images
        html_resp = client.get("/api/documents/doc_ba_test/berita-acara")
        assert html_resp.status_code == 200
        html_text = html_resp.text
        for expected in (
            "TPP-9988",
            "WH CIKARANG TIMUR",
            "28/11/2026",
            "021-7778889",
            "14:22:10",
            "Cikarang, Jumat 28 November 2026",
            "Dedi",
            "Hendra",
            "Lia",
            "Diterima Oleh",
            "Disetujui Oleh",
            "Dibuat Oleh",
            "data:image/png;base64,",
        ):
            assert expected in html_text, f"Missing in print HTML: {expected}"

        # Excel export must also include all fields + embedded signature images
        xlsx_out = str(tmp_path / "ba_test.xlsx")
        doc_loaded = database.get_document_by_id("doc_ba_test", db_path=db_file)
        report_exporter.generate_excel_report(doc_loaded, output_path=xlsx_out)
        wb = openpyxl.load_workbook(xlsx_out)
        ws = wb.active
        all_cells = [
            str(cell.value)
            for row in ws.iter_rows(values_only=False)
            for cell in row
            if cell.value is not None
        ]
        joined = " | ".join(all_cells)
        for expected in ("TPP-9988", "WH CIKARANG TIMUR", "28/11/2026", "021-7778889", "14:22:10", "Cikarang, Jumat 28 November 2026", "Dedi", "Hendra", "Lia", "Diterima Oleh"):
            assert expected in joined, f"Missing in Excel export: {expected}"
        assert len(ws._images) == 2
    finally:
        database.DEFAULT_DB_PATH = orig_db_path
