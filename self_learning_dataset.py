"""
Self-Learning Dataset Archival & Manifest Manager.

Every time an operator verifies or corrects a row Qty in the QC Workbench,
this module archives the exact Qty crop PNG into `dataset/self_learning/images/`,
upserts the verified `(image, label)` record into SQLite (`self_learning_samples`),
and keeps `labels.jsonl` synchronized so deleting temporary document tabs never
destroys accumulated fine-tuning training data.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional

import cv2

from database import get_connection, init_db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_DIR = os.path.join(BASE_DIR, "dataset", "self_learning")
HTR_DIGITS_DIR = os.path.join(BASE_DIR, "dataset", "handwritten_digits")
HTR_LINES_DIR = os.path.join(BASE_DIR, "dataset", "handwritten_lines")
TARGET_RECOMMENDED_SAMPLES = 100
TARGET_OPTIMAL_SAMPLES = 200


def _ensure_dataset_dirs(dataset_dir: str) -> str:
    img_dir = os.path.join(dataset_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    return img_dir


def _sanitize_slug(raw: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", str(raw or "doc"))
    return clean[:64] or "doc"


def _compute_file_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_raw_crop_sibling(src_abs_path: str) -> str:
    """Prefer sibling `qty_raw_XX.png` (1x lossless) over 2x UI display crop `qty_XX.png`."""
    if not src_abs_path:
        return src_abs_path
    dirname, base = os.path.split(src_abs_path)
    m = re.fullmatch(r"qty_(\d+)\.png", base)
    if m:
        raw_cand = os.path.join(dirname, f"qty_raw_{m.group(1)}.png")
        if os.path.isfile(raw_cand):
            return raw_cand
    return src_abs_path


def _archive_crop_png(src_abs_path: str, dest_abs_path: str) -> str:
    """
    Archive the crop safely as PNG (automatically preferring raw 1x lossless crop
    when available to prevent train-inference domain mismatch).
    """
    src_abs_path = _resolve_raw_crop_sibling(src_abs_path)
    if not src_abs_path or not os.path.isfile(src_abs_path):
        raise FileNotFoundError(f"Source crop image not found: {src_abs_path}")

    src_real = os.path.abspath(src_abs_path)
    dst_real = os.path.abspath(dest_abs_path)
    if src_real != dst_real:
        img = cv2.imread(src_real)
        if img is None:
            raise ValueError(f"Unable to decode crop image: {src_abs_path}")
        cv2.imwrite(dst_real, img)

    return _compute_file_sha256(dst_real)


def _sync_manifest_jsonl(db_path: Optional[str], dataset_dir: str):
    """Write an atomic `labels.jsonl` snapshot from SQLite `self_learning_samples`."""
    _ensure_dataset_dirs(dataset_dir)
    manifest_path = os.path.join(dataset_dir, "labels.jsonl")
    tmp_path = manifest_path + ".tmp"

    samples = list_self_learning_samples(limit=100000, offset=0, db_path=db_path)
    with open(tmp_path, "w", encoding="utf-8") as f:
        for s in samples:
            entry = {
                "id": s["id"],
                "doc_id": s["doc_id"],
                "row_id": s["row_id"],
                "plu": s["plu"],
                "label_text": s["label_text"],
                "qty_value": s["qty_value"],
                "sample_image_path": s["sample_image_path"],
                "source_kind": s["source_kind"],
                "ocr_predicted_qty": s["ocr_predicted_qty"],
                "operator_action": s["operator_action"],
                "image_sha256": s["image_sha256"],
                "updated_at": s["updated_at"],
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    os.replace(tmp_path, manifest_path)


def collect_triage_sample(
    doc_id: str,
    row_id: int,
    verified_qty: int,
    crop_abs_path: str,
    plu: str = "",
    crop_rel_url: str = "",
    ocr_predicted_qty: Optional[int] = None,
    ocr_conf: float = 0.0,
    operator_action: str = "CONFIRMED_BY_OPERATOR",
    source_kind: Optional[str] = None,
    db_path: Optional[str] = None,
    dataset_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Archive a verified `(Qty crop, ground-truth integer)` training pair cleanly.
    Deduplicates on `(doc_id, row_id)` so operator edits update the ground truth
    instead of producing contradictory duplicates.
    """
    if verified_qty is None or int(verified_qty) <= 0:
        raise ValueError(f"verified_qty must be a positive integer, got {verified_qty!r}")

    qty_int = int(verified_qty)
    label_text = str(qty_int)
    ds_dir = dataset_dir or DEFAULT_DATASET_DIR
    img_dir = _ensure_dataset_dirs(ds_dir)
    init_db(db_path)

    slug = _sanitize_slug(doc_id)
    filename = f"{slug}_row{int(row_id):03d}.png"
    dest_abs = os.path.join(img_dir, filename)
    sha256 = _archive_crop_png(crop_abs_path, dest_abs)
    rel_in_dataset = os.path.join("images", filename).replace("\\", "/")

    if source_kind is None:
        source_kind = "SAMPLE_SHEET" if doc_id in ("doc1", "doc2") else "DYNAMIC_UPLOAD"

    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO self_learning_samples (
            doc_id, row_id, plu, label_text, qty_value, sample_image_path,
            source_crop_path, source_kind, ocr_predicted_qty, ocr_conf,
            operator_action, image_sha256, updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(doc_id, row_id) DO UPDATE SET
            plu = excluded.plu,
            label_text = excluded.label_text,
            qty_value = excluded.qty_value,
            sample_image_path = excluded.sample_image_path,
            source_crop_path = excluded.source_crop_path,
            source_kind = excluded.source_kind,
            ocr_predicted_qty = COALESCE(self_learning_samples.ocr_predicted_qty, excluded.ocr_predicted_qty),
            ocr_conf = excluded.ocr_conf,
            operator_action = excluded.operator_action,
            image_sha256 = excluded.image_sha256,
            updated_at = CURRENT_TIMESTAMP
        """,
        (
            str(doc_id),
            int(row_id),
            str(plu or ""),
            label_text,
            qty_int,
            rel_in_dataset,
            str(crop_rel_url or ""),
            str(source_kind),
            int(ocr_predicted_qty) if ocr_predicted_qty is not None and int(ocr_predicted_qty) >= 0 else None,
            float(ocr_conf or 0.0),
            str(operator_action or "CONFIRMED_BY_OPERATOR"),
            sha256,
        ),
    )
    conn.commit()
    cursor.execute(
        "SELECT * FROM self_learning_samples WHERE doc_id = ? AND row_id = ?",
        (str(doc_id), int(row_id)),
    )
    row = dict(cursor.fetchone())
    conn.close()

    _sync_manifest_jsonl(db_path=db_path, dataset_dir=ds_dir)
    row["sample_image_abs"] = dest_abs
    row["image_url"] = f"/dataset/self_learning/{rel_in_dataset}"
    return row


def list_self_learning_samples(
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[str] = None,
    dataset_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return persisted training pairs ordered by most recently updated."""
    init_db(db_path)
    ds_dir = dataset_dir or DEFAULT_DATASET_DIR
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT * FROM self_learning_samples
        ORDER BY updated_at DESC, id DESC
        LIMIT ? OFFSET ?
        """,
        (int(limit), int(offset)),
    )
    rows = []
    for r in cursor.fetchall():
        item = dict(r)
        rel = item["sample_image_path"].replace("\\", "/")
        item["sample_image_abs"] = os.path.join(ds_dir, rel)
        item["image_url"] = f"/dataset/self_learning/{rel}"
        rows.append(item)
    conn.close()
    return rows


def delete_self_learning_sample(
    sample_id: int,
    db_path: Optional[str] = None,
    dataset_dir: Optional[str] = None,
) -> bool:
    """Remove a training sample record and its archived image cleanly."""
    init_db(db_path)
    ds_dir = dataset_dir or DEFAULT_DATASET_DIR
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT sample_image_path FROM self_learning_samples WHERE id = ?", (int(sample_id),))
    rec = cursor.fetchone()
    if not rec:
        conn.close()
        return False

    img_abs = os.path.join(ds_dir, rec["sample_image_path"])
    cursor.execute("DELETE FROM self_learning_samples WHERE id = ?", (int(sample_id),))
    conn.commit()
    conn.close()

    if os.path.isfile(img_abs):
        try:
            os.remove(img_abs)
        except OSError:
            pass

    _sync_manifest_jsonl(db_path=db_path, dataset_dir=ds_dir)
    return True


def get_self_learning_stats(
    db_path: Optional[str] = None,
    dataset_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarize collected dataset volume, class distribution, and fine-tune readiness."""
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT label_text, source_kind, ocr_predicted_qty, qty_value FROM self_learning_samples")
    rows = cursor.fetchall()
    conn.close()

    digit_counts = {str(d): 0 for d in range(10)}
    dynamic_count = 0
    sample_sheet_count = 0
    corrections_count = 0

    for r in rows:
        lbl = str(r["label_text"] or "")
        for ch in lbl:
            if ch in digit_counts:
                digit_counts[ch] += 1
        if r["source_kind"] == "DYNAMIC_UPLOAD":
            dynamic_count += 1
        else:
            sample_sheet_count += 1
        pred = r["ocr_predicted_qty"]
        if pred is not None and int(pred) != int(r["qty_value"]):
            corrections_count += 1

    total = len(rows)
    if total < 10:
        readiness = "COLLECTING"
        readiness_label = f"Butuh minimal 10 sampel (terkumpul {total})"
    elif total < TARGET_RECOMMENDED_SAMPLES:
        readiness = "EXPERIMENTAL"
        readiness_label = f"Siap latih uji coba ({total}/{TARGET_RECOMMENDED_SAMPLES} target optimal)"
    else:
        readiness = "OPTIMAL"
        readiness_label = f"Siap Fine-Tune Optimal ({total} sampel)"

    return {
        "total_samples": total,
        "dynamic_uploads_count": dynamic_count,
        "sample_sheets_count": sample_sheet_count,
        "corrections_count": corrections_count,
        "target_recommended": TARGET_RECOMMENDED_SAMPLES,
        "target_optimal": TARGET_OPTIMAL_SAMPLES,
        "progress_pct": min(100, round((total / float(TARGET_RECOMMENDED_SAMPLES)) * 100)),
        "readiness": readiness,
        "readiness_label": readiness_label,
        "digit_distribution": digit_counts,
        "dataset_dir": dataset_dir or DEFAULT_DATASET_DIR,
    }


def harvest_verified_rows_from_document(
    doc_id: str,
    db_path: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Batch-archive all already-verified (`CONFIRMED` or `OPERATOR_CONFIRMED`) rows
    of a persisted document into the self-learning dataset.
    """
    from database import get_document_by_id

    doc = get_document_by_id(doc_id, db_path=db_path)
    if not doc:
        raise ValueError(f"Dokumen {doc_id} tidak ditemukan")

    root_dir = base_dir or BASE_DIR
    archived = 0
    skipped = 0

    for row in doc.get("rows", []):
        status = str(row.get("status", ""))
        qty = row.get("qty")
        crop_url = str(row.get("qty_crop_url") or "")
        if "CONFIRM" not in status or qty is None or int(qty) <= 0 or not crop_url:
            skipped += 1
            continue

        crop_abs = os.path.join(root_dir, crop_url.lstrip("/").replace("/", os.sep))
        if not os.path.isfile(crop_abs):
            skipped += 1
            continue

        cands = row.get("candidates") or []
        confs = row.get("confs") or []
        ocr_pred = cands[0] if cands else None
        ocr_conf = float(confs[0]) if confs else 0.0

        effective_row_id = int(row["row_id"] if "row_id" in row else row["id"])
        collect_triage_sample(
            doc_id=doc_id,
            row_id=effective_row_id,
            plu=str(row.get("plu") or ""),
            verified_qty=int(qty),
            crop_abs_path=crop_abs,
            crop_rel_url=crop_url,
            ocr_predicted_qty=ocr_pred,
            ocr_conf=ocr_conf,
            operator_action="HARVESTED_VERIFIED_ROW",
            db_path=db_path,
            dataset_dir=dataset_dir,
        )
        archived += 1

    return {"doc_id": doc_id, "archived": archived, "skipped": skipped}


def _upsert_htr_manifest_sample(
    folder: str,
    doc_id: str,
    row_id: int,
    label: str,
    crop_abs_path: str,
    operator_action: str = "HTR_OPERATOR_VERIFIED",
) -> Optional[Dict[str, Any]]:
    """Archive a verified handwritten crop into `<folder>/images/` and dedup-upsert `<folder>/labels.jsonl`."""
    clean_lbl = str(label or "").upper().strip()
    if not clean_lbl or clean_lbl == "-" or not crop_abs_path or not os.path.isfile(crop_abs_path):
        return None

    img_dir = _ensure_dataset_dirs(folder)
    slug = _sanitize_slug(doc_id)
    rel_img = f"images/{slug}_r{int(row_id):02d}.png"
    dest_abs = os.path.join(folder, rel_img.replace("/", os.sep))
    sha256 = _archive_crop_png(crop_abs_path, dest_abs)

    manifest_path = os.path.join(folder, "labels.jsonl")
    records: List[Dict[str, Any]] = []
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                # Dedup by (doc_id, row_id) or identical image_sha256
                if rec.get("doc_id") == doc_id and int(rec.get("row_id", -1)) == int(row_id):
                    continue
                if rec.get("image_sha256") == sha256:
                    continue
                records.append(rec)

    new_rec = {
        "image_path": rel_img,
        "label": clean_lbl,
        "doc_id": doc_id,
        "row_id": int(row_id),
        "image_sha256": sha256,
        "operator_action": operator_action,
    }
    records.append(new_rec)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return new_rec


def collect_htr_sample(
    doc_id: str,
    row_id: int,
    verified_name: Optional[str] = None,
    verified_qty: Optional[int] = None,
    name_crop_abs: Optional[str] = None,
    qty_crop_abs: Optional[str] = None,
    operator_action: str = "HTR_OPERATOR_VERIFIED",
    digits_dir: Optional[str] = None,
    lines_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Archive operator-verified handwritten crops into `dataset/handwritten_digits/`
    and `dataset/handwritten_lines/` so `train_htr_models.py` can fine-tune on real samples.
    """
    d_dir = digits_dir or HTR_DIGITS_DIR
    l_dir = lines_dir or HTR_LINES_DIR
    saved_digit = None
    saved_line = None

    if verified_qty is not None and int(verified_qty) > 0 and qty_crop_abs:
        saved_digit = _upsert_htr_manifest_sample(
            d_dir, doc_id, row_id, str(int(verified_qty)), qty_crop_abs, operator_action
        )
    if verified_name and str(verified_name).strip() not in ("", "-") and name_crop_abs:
        saved_line = _upsert_htr_manifest_sample(
            l_dir, doc_id, row_id, str(verified_name).strip().upper(), name_crop_abs, operator_action
        )
    return {"digit_saved": saved_digit is not None, "line_saved": saved_line is not None}


def get_htr_dataset_stats(
    digits_dir: Optional[str] = None,
    lines_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Return sample counts in `dataset/handwritten_digits/` and `dataset/handwritten_lines/`."""
    d_dir = digits_dir or HTR_DIGITS_DIR
    l_dir = lines_dir or HTR_LINES_DIR

    def _count_jsonl(folder: str) -> int:
        mp = os.path.join(folder, "labels.jsonl")
        if not os.path.isfile(mp):
            return 0
        with open(mp, "r", encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())

    return {
        "handwritten_digits_count": _count_jsonl(d_dir),
        "handwritten_lines_count": _count_jsonl(l_dir),
        "digits_dir": d_dir,
        "lines_dir": l_dir,
    }
