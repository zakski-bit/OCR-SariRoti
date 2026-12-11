"""
SQLite Persistence Module for Form 4T Retur Documents, Dynamic Rows,
Master Catalog, and Audit Trail.
"""

import os
import json
import sqlite3
import datetime
from typing import List, Dict, Any, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "retur_database.db")

# Master Catalog of Sari Roti Form 4T Products
INITIAL_CATALOG_SEED = [
    {"plu": "010692", "name": "SARI ROTI TAWAR KUPAS CALCIUM", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "500492", "name": "SARI ROTI TAWAR DOUBLE SOFT 360G", "unit": "PCS", "standard_conv": "1 * 1"},
    {"plu": "183352", "name": "SARI ROTI SW COKLAT 49G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "000672", "name": "SARI ROTI SW KRIM KEJU 49G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "046952", "name": "SARI ROTI SOBEK CKT SRKAYA 214G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "046782", "name": "SARI ROTI TAWAR SPECIAL", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "004812", "name": "SARI ROTI TAWAR GANDUM", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "016832", "name": "SARI ROTI COKLAT 69G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "946962", "name": "SARI ROTI SOBEK COKLAT KEJU 214G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "946972", "name": "SARI ROTI SOBEK COKLAT 214G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "038732", "name": "SARI ROTI KASUR SUSU 180G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "000992", "name": "SARI ROTI SISIR MENTEGA 155G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "007002", "name": "SARI ROTI ZPR CREAMY CKT 55G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "009812", "name": "SARI ROTI COKLAT KEJU 69G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "117102", "name": "SARI ROTI KASUR KEJU 180G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "007112", "name": "SARI ROTI SOBEK COKLAT STR 180G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "005632", "name": "SARI KUE BAMKUHEN ORI 45G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "007142", "name": "SARI ROTI TAWAR GANDUM KUPAS 200G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "029952", "name": "SARI ROTI SW GDM KRIM KEJU 46G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "001482", "name": "SARI KUE DORAYAKI COKLAT 55G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "004742", "name": "SARI KUE CHEESE CAKE ORI 70G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "024842", "name": "SARI ROTI TAWAR SPC JUMBO 555G", "unit": "PCS", "standard_conv": "1 * 1"},
    {"plu": "124852", "name": "SARI ROTI TAWAR KUPAS JUMBO 300G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "004342", "name": "SARI ROTI TAWAR MILKY SOFT 360G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "007922", "name": "SARI ROTI TAWAR MSOFT JUMBO 540G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "174992", "name": "SARI ROTI KASUR KRIM MESSES 185G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "003402", "name": "SARI ROTI SOBEK DUO COKELAT 114G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "003422", "name": "SARI ROTI SOBEK DUO CKTKEJU 107G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "104762", "name": "SARI ROTI SW ZUPERCRM CHOCO 45G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "001592", "name": "SARI ROTI SW CHOCO BLAST 45G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "038742", "name": "SARI ROTI KASUR COKELAT 200G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "085102", "name": "SARI ROTI SW ZPR STRAWBERRY 43G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "006112", "name": "SARI ROTI TAWAR KLASIK 360G", "unit": "PCS", "standard_conv": "1 * 1"},
    {"plu": "085152", "name": "SARI KUE WAFFLE ORI 35G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "001483", "name": "SARI KUE DORAYAKI MARTABAK 55G", "unit": "BAG", "standard_conv": "1 * 1"},
    {"plu": "100102", "name": "SARI ROTI SW SRIKAYA MEDAN 49G", "unit": "PCS", "standard_conv": "1 * 1"},
    {"plu": "000702", "name": "SARI ROTI ZPR CREAMY KEJU 55G", "unit": "BAG", "standard_conv": "1 * 1"}
]


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None):
    """Initializes tables and seeds initial master catalog if empty."""
    conn = get_connection(db_path)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        filename TEXT NOT NULL,
        image_path TEXT NOT NULL,
        signature TEXT DEFAULT '',
        total_rows INTEGER DEFAULT 0,
        total_qty INTEGER DEFAULT 0,
        quarantined_count INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS document_rows (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT NOT NULL,
        row_id INTEGER NOT NULL,
        plu TEXT NOT NULL,
        name TEXT NOT NULL,
        unit TEXT NOT NULL,
        qty INTEGER NOT NULL,
        conv TEXT DEFAULT '1 * 1',
        batch TEXT DEFAULT '',
        conf TEXT DEFAULT '99.0%',
        status TEXT DEFAULT 'CONFIRMED',
        candidates_json TEXT DEFAULT '[]',
        confs_json TEXT DEFAULT '[]',
        note TEXT DEFAULT '',
        qty_crop_url TEXT DEFAULT '',
        row_crop_url TEXT DEFAULT '',
        FOREIGN KEY (doc_id) REFERENCES documents (id) ON DELETE CASCADE
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS master_catalog (
        plu TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        unit TEXT NOT NULL,
        standard_conv TEXT DEFAULT '1 * 1'
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS audit_trail (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT NOT NULL,
        row_id INTEGER NOT NULL,
        plu TEXT NOT NULL,
        raw_candidates TEXT,
        operator_value INTEGER,
        operator_action TEXT,
        crop_path TEXT,
        note TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS self_learning_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT NOT NULL,
        row_id INTEGER NOT NULL,
        plu TEXT DEFAULT '',
        label_text TEXT NOT NULL,
        qty_value INTEGER NOT NULL,
        sample_image_path TEXT NOT NULL,
        source_crop_path TEXT DEFAULT '',
        source_kind TEXT DEFAULT 'DYNAMIC_UPLOAD',
        ocr_predicted_qty INTEGER DEFAULT NULL,
        ocr_conf REAL DEFAULT 0.0,
        operator_action TEXT DEFAULT 'CONFIRMED_BY_OPERATOR',
        image_sha256 TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(doc_id, row_id)
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS verified_returs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT UNIQUE NOT NULL,
        doc_name TEXT NOT NULL,
        operator_name TEXT DEFAULT 'Operator QC',
        signature TEXT DEFAULT '-',
        total_rows INTEGER DEFAULT 0,
        total_qty INTEGER DEFAULT 0,
        audit_status TEXT DEFAULT 'VERIFIED',
        rows_json TEXT DEFAULT '[]',
        verified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS conveyor_cv_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id TEXT UNIQUE NOT NULL,
        source_name TEXT DEFAULT 'Conveyor Vision',
        items_json TEXT DEFAULT '[]',
        total_qty INTEGER DEFAULT 0,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Seed master catalog if empty
    cursor.execute("SELECT COUNT(*) FROM master_catalog")
    count = cursor.fetchone()[0]
    if count == 0:
        for item in INITIAL_CATALOG_SEED:
            cursor.execute(
                "INSERT OR REPLACE INTO master_catalog (plu, name, unit, standard_conv) VALUES (?, ?, ?, ?)",
                (item["plu"], item["name"], item["unit"], item["standard_conv"])
            )
    else:
        # Startup sync: align each seeded PLU to the canonical (correctly spaced) name.
        # Fixes DBs created before the seed typo fix — PLUs are not a field standard, the
        # factory seed is the authority for the master catalog display name.
        for item in INITIAL_CATALOG_SEED:
            cursor.execute(
                "UPDATE master_catalog SET name = ?, unit = ?, standard_conv = ? WHERE plu = ?",
                (item["name"], item["unit"], item["standard_conv"], item["plu"])
            )

    # Safe schema migrations for raw OCR fields, per-field crops, and ground truth
    existing_doc_cols = {r[1] for r in cursor.execute("PRAGMA table_info(documents)").fetchall()}
    if "ground_truth_json" not in existing_doc_cols:
        cursor.execute("ALTER TABLE documents ADD COLUMN ground_truth_json TEXT DEFAULT ''")
    if "declared_total" not in existing_doc_cols:
        cursor.execute("ALTER TABLE documents ADD COLUMN declared_total INTEGER DEFAULT NULL")
    if "berita_acara_json" not in existing_doc_cols:
        cursor.execute("ALTER TABLE documents ADD COLUMN berita_acara_json TEXT DEFAULT ''")

    existing_vr_cols = {r[1] for r in cursor.execute("PRAGMA table_info(verified_returs)").fetchall()}
    if "berita_acara_json" not in existing_vr_cols:
        cursor.execute("ALTER TABLE verified_returs ADD COLUMN berita_acara_json TEXT DEFAULT ''")

    existing_row_cols = {r[1] for r in cursor.execute("PRAGMA table_info(document_rows)").fetchall()}
    for col in ("raw_ocr_plu", "raw_ocr_name", "raw_ocr_qty", "name_crop_url", "plu_crop_url", "model_name", "exp_date", "keterangan", "row_bbox_json", "qty_bbox_json"):
        if col not in existing_row_cols:
            default_val = "[]" if col.endswith("_json") else ("-" if col in ("model_name", "exp_date", "keterangan") else "")
            cursor.execute(f"ALTER TABLE document_rows ADD COLUMN {col} TEXT DEFAULT '{default_val}'")
    if "htr_used" not in existing_row_cols:
        cursor.execute("ALTER TABLE document_rows ADD COLUMN htr_used INTEGER DEFAULT 0")

    conn.commit()
    conn.close()


def save_document(doc_meta: Dict[str, Any], rows: List[Dict[str, Any]], db_path: Optional[str] = None):
    """Saves or updates a document and all its constituent rows."""
    conn = get_connection(db_path)
    cursor = conn.cursor()

    from form4t_metadata import normalize_berita_acara

    doc_id = doc_meta["doc_id"]
    ba_obj = normalize_berita_acara(doc_meta.get("berita_acara"))
    if not ba_obj.get("jam_cetak") and str(doc_meta.get("signature") or "").strip() not in ("", "-", "dynamic", "unrecognized"):
        ba_obj["jam_cetak"] = str(doc_meta.get("signature") or "").strip()
    ba_json = json.dumps(ba_obj, ensure_ascii=False)
    computed_total = sum(int(r["qty"]) for r in rows if r.get("qty") is not None and int(r["qty"]) >= 0)
    cursor.execute("""
    INSERT OR REPLACE INTO documents 
    (id, name, filename, image_path, signature, total_rows, total_qty, quarantined_count, declared_total, berita_acara_json, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
    """, (
        doc_id,
        doc_meta.get("name", f"Dokumen {doc_id}"),
        doc_meta.get("filename", "dokumen.jpg"),
        doc_meta.get("image_path", ""),
        doc_meta.get("signature", ""),
        doc_meta.get("total_rows", len(rows)),
        doc_meta.get("total_qty", computed_total),
        doc_meta.get("quarantined_count", sum(1 for r in rows if r.get("status") in ["QUARANTINE", "QUARANTINE_REVIEW"])),
        doc_meta.get("declared_total"),
        ba_json,
    ))

    # Delete existing rows for this document if replacing
    cursor.execute("DELETE FROM document_rows WHERE doc_id = ?", (doc_id,))

    for r in rows:
        candidates_json = json.dumps(r.get("candidates", []))
        confs_json = json.dumps(r.get("confs", []))
        row_bbox_json = json.dumps(r.get("row_bbox") or [])
        qty_bbox_json = json.dumps(r.get("qty_bbox") or [])
        raw_qty = r.get("qty")
        db_qty = -1 if raw_qty is None else int(raw_qty)
        cursor.execute("""
        INSERT INTO document_rows
        (doc_id, row_id, plu, name, unit, qty, conv, batch, model_name, exp_date, keterangan, row_bbox_json, qty_bbox_json, conf, status, candidates_json, confs_json, note, qty_crop_url, row_crop_url, raw_ocr_plu, raw_ocr_name, raw_ocr_qty, name_crop_url, plu_crop_url, htr_used)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            doc_id,
            r.get("id") or r.get("row_id"),
            r.get("plu", "-") or "-",
            r.get("name", "-") or "-",
            r.get("unit", "-") or "-",
            db_qty,
            r.get("conv") if str(r.get("conv") or "").strip() else "-",
            r.get("batch") if str(r.get("batch") or "").strip() else "-",
            r.get("model_name") if str(r.get("model_name") or "").strip() else "-",
            r.get("exp_date") if str(r.get("exp_date") or "").strip() else "-",
            r.get("keterangan") if str(r.get("keterangan") or "").strip() else "-",
            row_bbox_json,
            qty_bbox_json,
            r.get("conf", "99.0%"),
            r.get("status", "CONFIRMED"),
            candidates_json,
            confs_json,
            r.get("note", ""),
            r.get("qty_crop_url", ""),
            r.get("row_crop_url", ""),
            r.get("raw_ocr_plu", ""),
            r.get("raw_ocr_name", ""),
            r.get("raw_ocr_qty", ""),
            r.get("name_crop_url", ""),
            r.get("plu_crop_url", ""),
            1 if r.get("htr_used") else 0,
        ))

    conn.commit()
    conn.close()


def get_all_documents(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Returns metadata for all persisted documents, newest first."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents ORDER BY created_at DESC")
    docs = []
    for row in cursor.fetchall():
        docs.append({
            "id": row["id"],
            "name": row["name"],
            "filename": row["filename"],
            "image_path": row["image_path"],
            "signature": row["signature"],
            "total_rows": row["total_rows"],
            "total_qty": row["total_qty"],
            "quarantined_count": row["quarantined_count"],
            "created_at": row["created_at"]
        })
    conn.close()
    return docs


def get_document_by_id(doc_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Returns complete document including all rows."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))
    doc_row = cursor.fetchone()
    if not doc_row:
        conn.close()
        return None

    cursor.execute("SELECT * FROM document_rows WHERE doc_id = ? ORDER BY row_id ASC", (doc_id,))
    rows = []
    for r in cursor.fetchall():
        candidates = []
        try:
            candidates = json.loads(r["candidates_json"])
        except Exception:
            candidates = []

        confs = []
        try:
            confs = json.loads(r["confs_json"])
        except Exception:
            confs = []

        row_keys = r.keys()
        qty_val = None if r["qty"] is not None and int(r["qty"]) < 0 else r["qty"]
        row_bbox = []
        qty_bbox = []
        try:
            if "row_bbox_json" in row_keys and r["row_bbox_json"]:
                row_bbox = json.loads(r["row_bbox_json"])
        except Exception:
            row_bbox = []
        try:
            if "qty_bbox_json" in row_keys and r["qty_bbox_json"]:
                qty_bbox = json.loads(r["qty_bbox_json"])
        except Exception:
            qty_bbox = []

        rows.append({
            "id": r["row_id"],
            "row_id": r["row_id"],
            "plu": r["plu"],
            "name": r["name"],
            "unit": r["unit"],
            "qty": qty_val,
            "conv": r["conv"] or "-",
            "batch": r["batch"] or "-",
            "model_name": (r["model_name"] if "model_name" in row_keys and r["model_name"] else "-"),
            "exp_date": (r["exp_date"] if "exp_date" in row_keys and r["exp_date"] else "-"),
            "keterangan": (r["keterangan"] if "keterangan" in row_keys and r["keterangan"] else "-"),
            "row_bbox": row_bbox,
            "qty_bbox": qty_bbox,
            "conf": r["conf"],
            "status": r["status"],
            "candidates": candidates,
            "confs": confs,
            "note": r["note"],
            "qty_crop_url": r["qty_crop_url"],
            "row_crop_url": r["row_crop_url"],
            "raw_ocr_plu": r["raw_ocr_plu"] if "raw_ocr_plu" in row_keys else "",
            "raw_ocr_name": r["raw_ocr_name"] if "raw_ocr_name" in row_keys else "",
            "raw_ocr_qty": r["raw_ocr_qty"] if "raw_ocr_qty" in row_keys else "",
            "name_crop_url": r["name_crop_url"] if "name_crop_url" in row_keys else "",
            "plu_crop_url": r["plu_crop_url"] if "plu_crop_url" in row_keys else "",
            "htr_used": bool(r["htr_used"]) if "htr_used" in row_keys else False,
        })

    from form4t_metadata import normalize_berita_acara

    doc_keys = doc_row.keys()
    gt_raw = doc_row["ground_truth_json"] if "ground_truth_json" in doc_keys else ""
    has_gt = bool(gt_raw and gt_raw.strip())
    ba_raw = doc_row["berita_acara_json"] if "berita_acara_json" in doc_keys else ""
    try:
        ba_parsed = json.loads(ba_raw) if (ba_raw and ba_raw.strip()) else {}
    except Exception:
        ba_parsed = {}
    ba_norm = normalize_berita_acara(ba_parsed)
    if not ba_norm.get("jam_cetak") and str(doc_row["signature"] or "").strip() not in ("", "-", "dynamic", "unrecognized"):
        ba_norm["jam_cetak"] = str(doc_row["signature"] or "").strip()
    conn.close()
    return {
        "id": doc_row["id"],
        "doc_id": doc_row["id"],
        "name": doc_row["name"],
        "filename": doc_row["filename"],
        "image_path": doc_row["image_path"],
        "signature": doc_row["signature"],
        "total_rows": doc_row["total_rows"],
        "total_qty": doc_row["total_qty"],
        "quarantined_count": doc_row["quarantined_count"],
        "declared_total": doc_row["declared_total"] if "declared_total" in doc_keys else None,
        "has_ground_truth": has_gt,
        "ground_truth": json.loads(gt_raw) if has_gt else None,
        "berita_acara": ba_norm,
        "created_at": doc_row["created_at"],
        "rows": rows
    }


def update_document_berita_acara(
    doc_id: str,
    berita_acara_data: Dict[str, Any],
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Persists edited Berita Acara header metadata, date/location, and 3 TTD blocks."""
    from form4t_metadata import normalize_berita_acara

    norm = normalize_berita_acara(berita_acara_data)
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT signature FROM documents WHERE id = ?", (doc_id,))
    existing = cursor.fetchone()
    if not existing:
        conn.close()
        return None
    new_sig = norm.get("jam_cetak") or existing["signature"] or ""
    cursor.execute(
        "UPDATE documents SET berita_acara_json = ?, signature = ? WHERE id = ?",
        (json.dumps(norm, ensure_ascii=False), new_sig, doc_id),
    )
    conn.commit()
    conn.close()
    return norm


def save_ground_truth(doc_id: str, gt_rows: List[Dict[str, Any]], db_path: Optional[str] = None):
    """Stores verified ground-truth transcription rows for honest CER & Exact Match evaluation."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE documents SET ground_truth_json = ? WHERE id = ?",
        (json.dumps(gt_rows, ensure_ascii=False), doc_id),
    )
    conn.commit()
    conn.close()


def update_row_confirmation(doc_id: str, row_id: int, confirmed_qty: int, operator_action: str = "CONFIRMED_BY_OPERATOR", note: str = "", db_path: Optional[str] = None):
    """Updates row quantity and marks status as OPERATOR_CONFIRMED, and logs to audit trail."""
    conn = get_connection(db_path)
    cursor = conn.cursor()

    # Update row
    cursor.execute("""
    UPDATE document_rows
    SET qty = ?, status = 'OPERATOR_CONFIRMED', note = ?
    WHERE doc_id = ? AND row_id = ?
    """, (confirmed_qty, note or f"Telah dikonfirmasi operator: {confirmed_qty}", doc_id, row_id))

    # Recalculate document totals
    cursor.execute("SELECT SUM(CASE WHEN qty >= 0 THEN qty ELSE 0 END), COUNT(CASE WHEN status LIKE '%QUARANTINE%' THEN 1 END) FROM document_rows WHERE doc_id = ?", (doc_id,))
    total_qty, quarantined_count = cursor.fetchone()
    total_qty = total_qty or 0
    quarantined_count = quarantined_count or 0

    cursor.execute("""
    UPDATE documents
    SET total_qty = ?, quarantined_count = ?
    WHERE id = ?
    """, (total_qty, quarantined_count, doc_id))

    # Insert into audit trail
    cursor.execute("SELECT plu, candidates_json, qty_crop_url FROM document_rows WHERE doc_id = ? AND row_id = ?", (doc_id, row_id))
    r = cursor.fetchone()
    plu = r["plu"] if r else ""
    cands = r["candidates_json"] if r else "[]"
    crop_path = r["qty_crop_url"] if r else ""

    cursor.execute("""
    INSERT INTO audit_trail
    (doc_id, row_id, plu, raw_candidates, operator_value, operator_action, crop_path, note)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (doc_id, row_id, plu, cands, confirmed_qty, operator_action, crop_path, note))

    conn.commit()
    conn.close()


def _clean_dash(val: Optional[str]) -> str:
    txt = str(val or "").strip()
    return txt if txt else "-"


def update_row_full_audit(
    doc_id: str,
    row_id: int,
    fields: Dict[str, Any],
    operator_action: str = "FULL_AUDIT_EDITED",
    db_path: Optional[str] = None,
):
    """
    Updates ALL auditable row fields (PLU, Nama Roti, Nama Model, Satuan, Qty, Konversi,
    No Batch, Exp Date, Keterangan), defaulting empty optional fields strictly to '-'.
    """
    conn = get_connection(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM document_rows WHERE doc_id = ? AND row_id = ?", (doc_id, row_id))
    existing = cursor.fetchone()
    if not existing:
        conn.close()
        raise ValueError(f"Baris {row_id} pada dokumen {doc_id} tidak ditemukan")

    plu = _clean_dash(fields.get("plu") if "plu" in fields else existing["plu"])
    name = _clean_dash(fields.get("name") if "name" in fields else existing["name"])
    model_name = _clean_dash(fields.get("model_name") if "model_name" in fields else existing["model_name"])
    unit = _clean_dash(fields.get("unit") if "unit" in fields else existing["unit"])
    conv = _clean_dash(fields.get("conv") if "conv" in fields else existing["conv"])
    batch = _clean_dash(fields.get("batch") if "batch" in fields else existing["batch"])
    exp_date = _clean_dash(fields.get("exp_date") if "exp_date" in fields else existing["exp_date"])
    keterangan = _clean_dash(fields.get("keterangan") if "keterangan" in fields else existing["keterangan"])

    raw_qty = fields.get("qty") if "qty" in fields else existing["qty"]
    db_qty = -1 if raw_qty is None or str(raw_qty).strip() == "" else int(raw_qty)
    status = "OPERATOR_CONFIRMED" if db_qty >= 0 else "QUARANTINE"
    note = str(fields.get("note") or "").strip() or (
        f"Audit operator: {name} | Qty={db_qty}" if db_qty >= 0 else "Qty masih kosong — perlu cek"
    )

    cursor.execute(
        """
        UPDATE document_rows
        SET plu = ?, name = ?, model_name = ?, unit = ?, qty = ?, conv = ?,
            batch = ?, exp_date = ?, keterangan = ?, status = ?, note = ?
        WHERE doc_id = ? AND row_id = ?
        """,
        (plu, name, model_name, unit, db_qty, conv, batch, exp_date, keterangan, status, note, doc_id, row_id),
    )

    cursor.execute(
        "SELECT SUM(CASE WHEN qty >= 0 THEN qty ELSE 0 END), COUNT(CASE WHEN status LIKE '%QUARANTINE%' OR qty < 0 THEN 1 END) FROM document_rows WHERE doc_id = ?",
        (doc_id,),
    )
    total_qty, quarantined_count = cursor.fetchone()
    cursor.execute(
        "UPDATE documents SET total_qty = ?, quarantined_count = ? WHERE id = ?",
        (total_qty or 0, quarantined_count or 0, doc_id),
    )

    cursor.execute(
        """
        INSERT INTO audit_trail
        (doc_id, row_id, plu, raw_candidates, operator_value, operator_action, crop_path, note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (doc_id, row_id, plu, existing["candidates_json"], db_qty if db_qty >= 0 else None, operator_action, existing["qty_crop_url"], note),
    )

    conn.commit()
    conn.close()


def delete_document(doc_id: str, db_path: Optional[str] = None):
    """Deletes document and cascades to document_rows."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM document_rows WHERE doc_id = ?", (doc_id,))
    cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()


def clear_all_documents(db_path: Optional[str] = None):
    """Deletes all documents and rows for a clean slate."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM document_rows")
    cursor.execute("DELETE FROM documents")
    cursor.execute("DELETE FROM verified_returs")
    conn.commit()
    conn.close()



def get_master_catalog(db_path: Optional[str] = None) -> List[Dict[str, str]]:
    """Returns all products in master catalog."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT plu, name, unit, standard_conv FROM master_catalog ORDER BY name ASC")
    items = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return items


def add_catalog_item(
    plu: str,
    name: str,
    unit: str = "BAG",
    standard_conv: str = "1 * 1",
    db_path: Optional[str] = None,
) -> Dict[str, str]:
    """Inserts or updates a SKU in dynamic SQLite master_catalog."""
    clean_plu = str(plu or "").strip()
    clean_name = str(name or "").strip().upper()
    clean_unit = str(unit or "BAG").strip().upper() or "BAG"
    clean_conv = str(standard_conv or "1 * 1").strip() or "1 * 1"
    if not clean_plu or not clean_name:
        raise ValueError("PLU dan Nama Produk wajib diisi")

    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO master_catalog (plu, name, unit, standard_conv) VALUES (?, ?, ?, ?)",
        (clean_plu, clean_name, clean_unit, clean_conv),
    )
    conn.commit()
    conn.close()
    return {"plu": clean_plu, "name": clean_name, "unit": clean_unit, "standard_conv": clean_conv}


def delete_catalog_item(plu: str, db_path: Optional[str] = None) -> bool:
    """Deletes a SKU from master_catalog by PLU."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM master_catalog WHERE plu = ?", (str(plu or "").strip(),))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def add_document_row(
    doc_id: str,
    fields: Dict[str, Any],
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Appends a manual/HTR-corrected row to an existing document and recomputes totals."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM documents WHERE id = ?", (doc_id,))
    if not cursor.fetchone():
        conn.close()
        raise ValueError(f"Dokumen {doc_id} tidak ditemukan")

    cursor.execute("SELECT COALESCE(MAX(row_id), 0) FROM document_rows WHERE doc_id = ?", (doc_id,))
    next_row_id = int(cursor.fetchone()[0]) + 1

    plu = _clean_dash(fields.get("plu"))
    name = _clean_dash(fields.get("name"))
    model_name = _clean_dash(fields.get("model_name"))
    unit = _clean_dash(fields.get("unit") or "BAG")
    conv = _clean_dash(fields.get("conv") or "1 * 1")
    batch = _clean_dash(fields.get("batch"))
    exp_date = _clean_dash(fields.get("exp_date"))
    keterangan = _clean_dash(fields.get("keterangan"))
    raw_qty = fields.get("qty")
    db_qty = -1 if raw_qty is None or str(raw_qty).strip() == "" else int(raw_qty)
    status = str(fields.get("status") or ("OPERATOR_CONFIRMED" if db_qty >= 0 else "QUARANTINE_REVIEW"))
    note = str(fields.get("note") or "").strip() or (
        f"Tambah baris manual operator: {name} | Qty={db_qty}" if db_qty >= 0 else "Baris manual — perlu cek"
    )

    cursor.execute(
        """
        INSERT INTO document_rows
        (doc_id, row_id, plu, name, model_name, unit, qty, conv, batch, exp_date, keterangan,
         conf, status, candidates_json, confs_json, note, qty_crop_url, row_crop_url)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doc_id, next_row_id, plu, name, model_name, unit, db_qty, conv, batch, exp_date, keterangan,
            "100.0%" if db_qty >= 0 else "0.0%", status, "[]", "[]", note, "", "",
        ),
    )

    cursor.execute(
        "SELECT COUNT(*), SUM(CASE WHEN qty >= 0 THEN qty ELSE 0 END), COUNT(CASE WHEN status LIKE '%QUARANTINE%' OR qty < 0 THEN 1 END) FROM document_rows WHERE doc_id = ?",
        (doc_id,),
    )
    total_rows, total_qty, quarantined_count = cursor.fetchone()
    cursor.execute(
        "UPDATE documents SET total_rows = ?, total_qty = ?, quarantined_count = ? WHERE id = ?",
        (total_rows or 0, total_qty or 0, quarantined_count or 0, doc_id),
    )
    cursor.execute(
        """
        INSERT INTO audit_trail
        (doc_id, row_id, plu, raw_candidates, operator_value, operator_action, crop_path, note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (doc_id, next_row_id, plu, "[]", db_qty if db_qty >= 0 else None, "MANUAL_ADD_ROW", "", note),
    )
    conn.commit()
    conn.close()
    return {"row_id": next_row_id, "document": get_document_by_id(doc_id, db_path=db_path)}


def save_conveyor_cv_run(
    doc_id: str,
    items: List[Dict[str, Any]],
    source_name: str = "Conveyor Vision",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves or updates Conveyor Computer Vision bread counts per model for a document."""
    clean_items = []
    total_qty = 0
    for item in items or []:
        mname = str(item.get("model_name") or "").strip().upper() or "LAINNYA"
        qty = max(0, int(item.get("cv_qty") or 0))
        clean_items.append({"model_name": mname, "cv_qty": qty})
        total_qty += qty

    src = str(source_name or "Conveyor Vision").strip() or "Conveyor Vision"
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO conveyor_cv_runs (doc_id, source_name, items_json, total_qty, updated_at)
        VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(doc_id) DO UPDATE SET
            source_name = excluded.source_name,
            items_json = excluded.items_json,
            total_qty = excluded.total_qty,
            updated_at = CURRENT_TIMESTAMP
        """,
        (doc_id, src, json.dumps(clean_items, ensure_ascii=False), total_qty),
    )
    conn.commit()
    conn.close()
    return {"doc_id": doc_id, "source_name": src, "items": clean_items, "total_qty": total_qty}


def get_conveyor_cv_run(doc_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Returns stored Conveyor Computer Vision count data for a document, if any."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT doc_id, source_name, items_json, total_qty, updated_at FROM conveyor_cv_runs WHERE doc_id = ?",
        (doc_id,),
    )
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    try:
        items = json.loads(row["items_json"] or "[]")
    except Exception:
        items = []
    return {
        "doc_id": row["doc_id"],
        "source_name": row["source_name"],
        "items": items,
        "total_qty": int(row["total_qty"] or 0),
        "updated_at": row["updated_at"],
    }
