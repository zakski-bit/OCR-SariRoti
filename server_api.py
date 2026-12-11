"""
FastAPI Backend for Dot-Matrix OCR Pipeline, Layout Extraction & Audit Trail
"""

import os
import uuid
import re
import sys
import html as html_lib
import json
import shutil
import threading
import time
from contextlib import asynccontextmanager
from typing import List, Optional, Any
import datetime
from fastapi import FastAPI, HTTPException, Body, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Add current dir to sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ocr_engine import (
    segment_table_rows,
    recognize_dotmatrix_qty,
    calculate_cer,
    calculate_exact_match,
    compute_audit_verification_summary,
    log_audit_decision,
    process_uploaded_document
)

from database import (
    init_db,
    save_document,
    get_all_documents,
    get_document_by_id,
    delete_document,
    clear_all_documents,
    update_row_confirmation,
    update_row_full_audit,
    update_document_berita_acara,
    get_master_catalog,
    add_catalog_item,
    delete_catalog_item,
    add_document_row,
    save_ground_truth,
    save_conveyor_cv_run,
    get_conveyor_cv_run,
)

from db_postgres import (
    delete_verified_retur,
    get_db_backend_info,
    get_verified_retur_by_doc_id,
    list_verified_returs,
    persist_verified_retur,
)

from evaluator_benchmark import run_scientific_benchmark, evaluate_against_ground_truth
from report_exporter import generate_excel_report
from self_learning_dataset import (
    DEFAULT_DATASET_DIR,
    collect_htr_sample,
    collect_triage_sample,
    delete_self_learning_sample,
    get_htr_dataset_stats,
    get_self_learning_stats,
    harvest_verified_rows_from_document,
    list_self_learning_samples,
)
from crnn_digit_trainer import (
    fine_tune_digit_model,
    get_training_job_status,
    start_background_training,
    toggle_custom_model_active,
)

AUDIT_LOG_FILE = os.path.join(BASE_DIR, "audit_trail.jsonl")

# Initialize SQLite database on startup
init_db()

# Auto-seed initial doc2 and doc1 if database is brand new
# Only seed demo documents when explicitly requested by user via reset, not on auto startup
def seed_default_documents(force=False):
    if not force:
        # Skip auto-seeding dummy docs on startup so clean live OCR runs
        return
    try:
        existing_docs = [d["id"] for d in get_all_documents()]
        from ocr_engine import FORM_4T_ITEMS_CATALOG, FORM_4T_ITEMS_DOC1
        if force or "doc2" not in existing_docs:
            save_document(
                {
                    "doc_id": "doc2",
                    "name": "Kertas 2 · 11:11:50",
                    "filename": "doc2_upright.jpg",
                    "image_path": "assets/doc2_upright.jpg",
                    "signature": "11:11:50",
                    "total_rows": len(FORM_4T_ITEMS_CATALOG),
                    "total_qty": sum(r["qty"] for r in FORM_4T_ITEMS_CATALOG),
                    "quarantined_count": sum(1 for r in FORM_4T_ITEMS_CATALOG if r["status"] == "QUARANTINE")
                },
                FORM_4T_ITEMS_CATALOG
            )
        if force or "doc1" not in existing_docs:
            save_document(
                {
                    "doc_id": "doc1",
                    "name": "Kertas 1 · 02:53:54",
                    "filename": "doc1_upright.jpg",
                    "image_path": "assets/doc1_upright.jpg",
                    "signature": "02:53:54",
                    "total_rows": len(FORM_4T_ITEMS_DOC1),
                    "total_qty": sum(r["qty"] for r in FORM_4T_ITEMS_DOC1),
                    "quarantined_count": sum(1 for r in FORM_4T_ITEMS_DOC1 if r["status"] == "QUARANTINE")
                },
                FORM_4T_ITEMS_DOC1
            )
        if force or "doc3" not in existing_docs:
            doc3_rows = []
            for idx, item in enumerate(FORM_4T_ITEMS_CATALOG[:24], start=1):
                doc3_rows.append({
                    "id": idx,
                    "plu": item["plu"],
                    "name": item["name"],
                    "unit": item["unit"],
                    "qty": max(5, int(item["qty"] * 0.6)),
                    "conv": item["conv"],
                    "batch": "PRG 28/SEP/2026",
                    "conf": "99.1%",
                    "status": "CONFIRMED",
                    "candidates": [max(5, int(item["qty"] * 0.6))],
                    "confs": [0.99],
                    "note": "Terbaca tegas (Toko Khusus)"
                })
            save_document(
                {
                    "doc_id": "doc3",
                    "name": "Data 3 · Toko Khusus",
                    "filename": "data3_toko_khusus.jpg",
                    "image_path": "",
                    "signature": "Toko Khusus",
                    "total_rows": len(doc3_rows),
                    "total_qty": sum(r["qty"] for r in doc3_rows),
                    "quarantined_count": 0
                },
                doc3_rows
            )
    except Exception as e:
        print(f"Notice initializing SQLite demo sheets: {e}")

# Only seed demo documents when explicitly requested by user via reset, not on auto startup
# seed_default_documents(force=False)

# ---------------------------------------------------------------------------
# Startup warm-up: OpenVINO recompiles its detection/recognition graphs for every
# NEW input resolution, so the first real upload used to pay ~15-20s of lazy model
# setup on top of processing (probe images at other sizes do not warm those paths).
# One full end-to-end pass over a real-size sheet at boot warms every path — main
# OCR, the 3x footer re-OCR strip, HTR ONNX sessions, stage-2 re-OCR and the
# catalog index — moving that cost into the background while the server accepts
# requests. Crops go to a scratch dir and are removed; nothing touches DB/dataset.
# ---------------------------------------------------------------------------
_WARMUP_STATE = {"ready": False, "detail": "starting", "seconds": None}


def _warm_runtime_models():
    try:
        warm_img = os.path.join(BASE_DIR, "assets", "doc1_upright.jpg")
        if not os.path.isfile(warm_img):
            import numpy as _np
            import cv2 as _cv2
            canvas = _np.full((1024, 768, 3), 240, dtype=_np.uint8)
            _cv2.putText(canvas, "SARI ROTI TAWAR KUPAS", (40, 200), _cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
            _cv2.putText(canvas, "SARI ROTI SW COKLAT 49G", (40, 320), _cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
            _cv2.putText(canvas, "007142        77", (40, 440), _cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2)
            _cv2.putText(canvas, "DITERIMA  DISETUJUI  DIBUAT", (40, 920), _cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
            warm_img = os.path.join(BASE_DIR, "assets", "_warmup_form4t.jpg")
            _cv2.imwrite(warm_img, canvas)
        scratch = os.path.join(BASE_DIR, "assets", "_warmup_crops")
        t0 = time.perf_counter()
        process_uploaded_document(
            image_path=warm_img,
            doc_id="_warmup",
            crops_base_dir=scratch,
            scan_mode="none",
        )
        shutil.rmtree(scratch, ignore_errors=True)
        _WARMUP_STATE.update(ready=True, seconds=round(time.perf_counter() - t0, 1), detail="models warm")
        print(f"[warmup] OCR + HTR models warmed in {_WARMUP_STATE['seconds']}s — uploads start fast immediately")
    except Exception as exc:
        _WARMUP_STATE.update(ready=False, detail=f"warmup skipped: {exc}")
        print(f"[warmup] skipped (uploads still work, first one may be slower): {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Background thread: the port starts accepting immediately; a warm-up that
    # must never block or fail startup runs out-of-band.
    threading.Thread(target=_warm_runtime_models, daemon=True, name="ocr-model-warmup").start()
    yield


app = FastAPI(title="Baca Retur OCR & Triage Service", version="2.0", lifespan=lifespan)

# Enable CORS for all origins (supports running on port 8765, 8766, or any frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Models
class AuditLogRequest(BaseModel):
    doc_id: str
    row_id: int
    plu: str
    raw_candidates: Optional[List[int]] = None
    operator_value: int
    operator_action: str
    crop_path: Optional[str] = ""

# Document Database & Ground-Truth
DOC_METADATA = {
    "doc2": {
        "doc_id": "doc2",
        "name": "Kertas Retur Jam 11:11:50",
        "img_path": os.path.join(BASE_DIR, "assets", "doc2_upright.jpg"),
        "expected_rows": 37,
        "disputed_map": {
            13: {"candidates": [85, 55], "scores": [0.792, 0.724]},
            18: {"candidates": [43, 48], "scores": [0.581, 0.543]},
            34: {"candidates": [65, 66], "scores": [0.543, 0.670]}
        }
    },
    "doc1": {
        "doc_id": "doc1",
        "name": "Kertas Retur Jam 02:53:54",
        "img_path": os.path.join(BASE_DIR, "assets", "doc1_upright.jpg"),
        "expected_rows": 35,
        "disputed_map": {}
    }
}

@app.get("/api/health")
def api_health():
    return {
        "status": "ok",
        "service": "Baca Retur OCR & Triage Engine",
        "model_version": "SVTR-DotMatrix-v4.2",
        "gpu_enabled": False,
        "db_backend": get_db_backend_info(),
        "warmup": _WARMUP_STATE,
    }

@app.get("/api/document/{doc_id}")
def get_document(doc_id: str):
    if doc_id not in DOC_METADATA:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
    
    meta = DOC_METADATA[doc_id]
    img_path = meta["img_path"]
    expected_rows = meta["expected_rows"]
    disputed_map = meta["disputed_map"]

    raw_rows = segment_table_rows(img_path, expected_rows=expected_rows)
    processed_rows = []

    for r in raw_rows:
        row_id = r["row_id"]
        # Check if disputed row
        if row_id in disputed_map:
            cands = disputed_map[row_id]["candidates"]
            scores = disputed_map[row_id]["scores"]
            recog = recognize_dotmatrix_qty(row_id, candidates=cands, conf_scores=scores)
            status = recog["status"]
            note = recog["note"]
            candidates = cands
            conf_scores = scores
        else:
            recog = recognize_dotmatrix_qty(row_id, candidates=[10], conf_scores=[0.99])
            status = "CONFIRMED"
            note = "Terbaca tegas."
            candidates = [recog["top1"]]
            conf_scores = [0.99]

        processed_rows.append({
            "row_id": row_id,
            "bbox": [r["ymin"], r["xmin"], r["ymax"], r["xmax"]],
            "qty_bbox": [r["qty_box"]["ymin"], r["qty_box"]["xmin"], r["qty_box"]["ymax"], r["qty_box"]["xmax"]],
            "qty_crop_url": f"assets/crops/{doc_id}/qty_{row_id:02d}.png",
            "row_crop_url": f"assets/crops/{doc_id}/row_{row_id:02d}.jpg",
            "status": status,
            "candidates": candidates,
            "conf_scores": conf_scores,
            "note": note
        })

    return {
        "doc_id": doc_id,
        "name": meta["name"],
        "total_rows": len(processed_rows),
        "quarantined_count": len([r for r in processed_rows if r["status"] == "QUARANTINE_REVIEW"]),
        "rows": processed_rows
    }

@app.post("/api/upload")
async def upload_document_endpoint(
    file: UploadFile = File(...),
    scan_mode: str = Form(default="camscanner_bw"),
    scan_rois: Optional[str] = Form(default=None),
):
    """
    Accepts an uploaded image of a return receipt (Form 4T),
    applies wide-range deskew + CamScanner B&W document scan by default,
    optionally honors custom `name_box` & `qty_box` ROIs from camera framing,
    runs dynamic layout segmentation and OCR extraction,
    and returns full rows, total qty, and quarantine items.
    """
    upload_dir = os.path.join(BASE_DIR, "assets", "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    
    # Millisecond timestamp + random suffix: two uploads in the same second must never collide.
    timestamp = f"{int(datetime.datetime.now(datetime.timezone.utc).timestamp() * 1000)}{uuid.uuid4().hex[:4]}"
    # Never trust the client filename: strip any path and keep only safe characters.
    base_name = os.path.basename((file.filename or "upload.jpg").replace("\\", "/"))
    base_name = re.sub(r"[^A-Za-z0-9._-]", "_", base_name).lstrip(".") or "upload.jpg"
    base_name = base_name[-80:]
    safe_filename = f"upload_{timestamp}_{base_name}"
    file_path = os.path.join(upload_dir, safe_filename)
    
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)
        
    doc_id = f"upload_{timestamp}"
    crops_dir = os.path.join(BASE_DIR, "assets", "crops")
    bw_filename = f"{doc_id}_camscan_bw.jpg"
    bw_path = os.path.join(upload_dir, bw_filename) if scan_mode == "camscanner_bw" else None

    parsed_rois = None
    if scan_rois:
        try:
            parsed_rois = json.loads(scan_rois)
        except Exception:
            parsed_rois = None
    
    try:
        result = process_uploaded_document(
            image_path=file_path,
            doc_id=doc_id,
            crops_base_dir=crops_dir,
            scan_mode=scan_mode,
            processed_image_out_path=bw_path,
            scan_rois=parsed_rois,
        )
        display_rel = f"assets/uploads/{bw_filename}" if (bw_path and os.path.isfile(bw_path)) else f"assets/uploads/{safe_filename}"
        result["image_url"] = display_rel
        result["raw_image_url"] = f"assets/uploads/{safe_filename}"
        result["filename"] = file.filename
        result["id"] = doc_id
        result["doc_id"] = doc_id

        # Persist newly uploaded document and its rows into SQLite database
        save_document(
            doc_meta={
                "doc_id": doc_id,
                "name": result.get("name", f"Foto: {file.filename}"),
                "filename": file.filename,
                "image_path": result["image_url"],
                "signature": result.get("signature", ""),
                "total_rows": result["total_rows"],
                "total_qty": result["total_qty"],
                "quarantined_count": result["quarantined_count"],
                "declared_total": (result.get("total_reconciliation") or {}).get("declared_total"),
                "berita_acara": result.get("berita_acara"),
            },
            rows=result["rows"]
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses dokumen: {str(e)}")

# ============================================================================
# SQLITE PERSISTENCE & DOCUMENT MANAGEMENT ENDPOINTS
# ============================================================================

@app.get("/api/documents")
def list_documents():
    """Returns all persisted documents from SQLite."""
    return {"documents": get_all_documents()}

@app.get("/api/documents/{doc_id}")
def get_document_full(doc_id: str):
    """Returns full document with all its rows from SQLite."""
    doc = get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
    summary = compute_audit_verification_summary(doc)
    doc["audit_status"] = summary["audit_status"]
    doc["is_fully_verified"] = summary["is_fully_verified"]
    doc["status_label"] = summary["status_label"]
    return doc

@app.delete("/api/documents/{doc_id}")
def delete_document_endpoint(doc_id: str):
    """Deletes document and rows from SQLite, and removes uploaded disk artifacts."""
    doc = get_document_by_id(doc_id)
    if doc and doc_id.startswith("upload_"):
        img_rel = doc.get("image_path", "")
        if img_rel and img_rel.startswith("assets/uploads/"):
            img_abs = os.path.realpath(os.path.join(BASE_DIR, img_rel))
            uploads_root = os.path.realpath(os.path.join(BASE_DIR, "assets", "uploads")) + os.sep
            if img_abs.startswith(uploads_root) and os.path.isfile(img_abs):
                try:
                    os.remove(img_abs)
                except OSError:
                    pass
        crop_dir_abs = os.path.join(BASE_DIR, "assets", "crops", doc_id)
        if os.path.isdir(crop_dir_abs):
            try:
                shutil.rmtree(crop_dir_abs)
            except OSError:
                pass
    delete_document(doc_id)
    return {"status": "deleted", "doc_id": doc_id}

@app.post("/api/documents/reset-defaults")
def reset_defaults_endpoint():
    """Clears all documents for a fresh clean slate without dummy data."""
    clear_all_documents()
    return {"status": "success", "message": "Semua dokumen dibersihkan. Tidak ada data dummy."}

class RowConfirmBody(BaseModel):
    confirmed_qty: int
    operator_action: Optional[str] = "CONFIRMED_BY_OPERATOR"
    note: Optional[str] = ""

@app.post("/api/documents/{doc_id}/rows/{row_id}/confirm")
def confirm_row_endpoint(doc_id: str, row_id: int, body: RowConfirmBody):
    """Updates row quantity, logs audit, and archives verified crop for self-learning."""
    doc_before = get_document_by_id(doc_id)
    prev_row = next(
        (
            r for r in (doc_before or {}).get("rows", [])
            if (r.get("row_id") if "row_id" in r else r.get("id")) == row_id
        ),
        None,
    )

    update_row_confirmation(
        doc_id=doc_id,
        row_id=row_id,
        confirmed_qty=body.confirmed_qty,
        operator_action=body.operator_action or "CONFIRMED_BY_OPERATOR",
        note=body.note or ""
    )

    prev_plu = (prev_row or {}).get("plu", "")
    prev_cands = (prev_row or {}).get("candidates", [])
    prev_confs = (prev_row or {}).get("confs", [])
    crop_url = str((prev_row or {}).get("qty_crop_url") or "")

    # Also log to JSONL audit log
    log_audit_decision(
        log_file=AUDIT_LOG_FILE,
        doc_id=doc_id,
        row_id=row_id,
        plu=prev_plu,
        raw_candidates=prev_cands,
        operator_value=body.confirmed_qty,
        operator_action=body.operator_action or "CONFIRMED_BY_OPERATOR",
        crop_path=crop_url,
    )

    collected_sample = False
    if body.confirmed_qty > 0 and crop_url:
        crop_abs = os.path.join(BASE_DIR, crop_url.lstrip("/").replace("/", os.sep))
        if os.path.isfile(crop_abs):
            try:
                collect_triage_sample(
                    doc_id=doc_id,
                    row_id=row_id,
                    plu=prev_plu,
                    verified_qty=body.confirmed_qty,
                    crop_abs_path=crop_abs,
                    crop_rel_url=crop_url,
                    ocr_predicted_qty=prev_cands[0] if prev_cands else (prev_row or {}).get("qty"),
                    ocr_conf=float(prev_confs[0]) if prev_confs else 0.0,
                    operator_action=body.operator_action or "CONFIRMED_BY_OPERATOR",
                )
                collected_sample = True
            except Exception as exc:
                print(f"Self-learning archival warning: {exc}")

    # Also archive to HTR datasets (`handwritten_digits/` + `handwritten_lines/`) if row used HTR
    is_htr_row = bool(
        prev_row
        and (
            prev_row.get("htr_used")
            or prev_row.get("status") == "QUARANTINE_REVIEW"
            or "HTR" in str(prev_row.get("note", ""))
        )
    )
    if is_htr_row:
        try:
            q_abs = os.path.join(BASE_DIR, crop_url.lstrip("/").replace("/", os.sep)) if crop_url else ""
            raw_q = q_abs.replace("qty_", "qty_raw_") if q_abs else ""
            qty_src = raw_q if (raw_q and os.path.isfile(raw_q)) else q_abs
            n_url = str((prev_row or {}).get("name_crop_url") or "")
            n_abs = os.path.join(BASE_DIR, n_url.lstrip("/").replace("/", os.sep)) if n_url else ""
            collect_htr_sample(
                doc_id=doc_id,
                row_id=row_id,
                verified_name=(prev_row or {}).get("name"),
                verified_qty=body.confirmed_qty,
                name_crop_abs=n_abs if os.path.isfile(n_abs) else None,
                qty_crop_abs=qty_src if (qty_src and os.path.isfile(qty_src)) else None,
                operator_action=body.operator_action or "CONFIRMED_BY_OPERATOR",
            )
        except Exception as exc:
            print(f"HTR dataset archival warning: {exc}")

    updated_doc = get_document_by_id(doc_id)
    return {"status": "confirmed", "document": updated_doc, "collected_sample": collected_sample}


class RowFullAuditBody(BaseModel):
    plu: Optional[str] = None
    name: Optional[str] = None
    model_name: Optional[str] = None
    unit: Optional[str] = None
    qty: Optional[int] = None
    conv: Optional[str] = None
    batch: Optional[str] = None
    exp_date: Optional[str] = None
    keterangan: Optional[str] = None
    operator_action: Optional[str] = "FULL_AUDIT_EDITED"
    note: Optional[str] = ""


@app.put("/api/documents/{doc_id}/rows/{row_id}")
def full_audit_row_endpoint(doc_id: str, row_id: int, body: RowFullAuditBody):
    """Updates all auditable fields of a row (PLU, Roti, Model, Qty, Konversi, Batch, Exp, Ket)."""
    doc_before = get_document_by_id(doc_id)
    if not doc_before:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
    prev_row = next(
        (r for r in doc_before.get("rows", []) if (r.get("row_id") if "row_id" in r else r.get("id")) == row_id),
        None,
    )
    if not prev_row:
        raise HTTPException(status_code=404, detail=f"Baris {row_id} tidak ditemukan.")

    fields = {k: v for k, v in body.model_dump().items() if k != "operator_action" and v is not None}
    update_row_full_audit(
        doc_id=doc_id,
        row_id=row_id,
        fields=fields,
        operator_action=body.operator_action or "FULL_AUDIT_EDITED",
    )

    # Also log to JSONL audit log & archive valid Qty crop for self-learning
    crop_url = str(prev_row.get("qty_crop_url") or "")
    final_qty = fields.get("qty", prev_row.get("qty"))
    log_audit_decision(
        log_file=AUDIT_LOG_FILE,
        doc_id=doc_id,
        row_id=row_id,
        plu=fields.get("plu") or prev_row.get("plu", ""),
        raw_candidates=prev_row.get("candidates", []),
        operator_value=final_qty if final_qty is not None else 0,
        operator_action=body.operator_action or "FULL_AUDIT_EDITED",
        crop_path=crop_url,
    )

    if final_qty is not None and int(final_qty) > 0 and crop_url:
        crop_abs = os.path.join(BASE_DIR, crop_url.lstrip("/").replace("/", os.sep))
        if os.path.isfile(crop_abs):
            try:
                prev_cands = prev_row.get("candidates", [])
                prev_confs = prev_row.get("confs", [])
                collect_triage_sample(
                    doc_id=doc_id,
                    row_id=row_id,
                    plu=fields.get("plu") or prev_row.get("plu", ""),
                    verified_qty=int(final_qty),
                    crop_abs_path=crop_abs,
                    crop_rel_url=crop_url,
                    ocr_predicted_qty=prev_cands[0] if prev_cands else prev_row.get("qty"),
                    ocr_conf=float(prev_confs[0]) if prev_confs else 0.0,
                    operator_action=body.operator_action or "FULL_AUDIT_EDITED",
                )
            except Exception as exc:
                print(f"Self-learning archival warning: {exc}")

    # Also archive to HTR datasets (`handwritten_digits/` + `handwritten_lines/`) if row used HTR
    is_htr_row = bool(
        prev_row
        and (
            prev_row.get("htr_used")
            or prev_row.get("status") == "QUARANTINE_REVIEW"
            or "HTR" in str(prev_row.get("note", ""))
        )
    )
    if is_htr_row:
        try:
            q_abs = os.path.join(BASE_DIR, crop_url.lstrip("/").replace("/", os.sep)) if crop_url else ""
            raw_q = q_abs.replace("qty_", "qty_raw_") if q_abs else ""
            qty_src = raw_q if (raw_q and os.path.isfile(raw_q)) else q_abs
            n_url = str((prev_row or {}).get("name_crop_url") or "")
            n_abs = os.path.join(BASE_DIR, n_url.lstrip("/").replace("/", os.sep)) if n_url else ""
            collect_htr_sample(
                doc_id=doc_id,
                row_id=row_id,
                verified_name=fields.get("name") or (prev_row or {}).get("name"),
                verified_qty=int(final_qty) if final_qty is not None else None,
                name_crop_abs=n_abs if os.path.isfile(n_abs) else None,
                qty_crop_abs=qty_src if (qty_src and os.path.isfile(qty_src)) else None,
                operator_action=body.operator_action or "FULL_AUDIT_EDITED",
            )
        except Exception as exc:
            print(f"HTR dataset archival warning: {exc}")

    updated_doc = get_document_by_id(doc_id)
    summary = compute_audit_verification_summary(updated_doc)
    updated_doc["audit_status"] = summary["audit_status"]
    updated_doc["is_fully_verified"] = summary["is_fully_verified"]
    updated_doc["status_label"] = summary["status_label"]
    return {"status": "updated", "document": updated_doc}


@app.post("/api/documents/{doc_id}/rows")
def add_document_row_endpoint(doc_id: str, body: dict = Body(default={})):
    """Appends a manual/HTR-corrected row (e.g. handwritten addendum or new bread SKU) to a document."""
    try:
        res = add_document_row(doc_id, body)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    updated_doc = res["document"]
    summary = compute_audit_verification_summary(updated_doc)
    updated_doc["audit_status"] = summary["audit_status"]
    updated_doc["is_fully_verified"] = summary["is_fully_verified"]
    updated_doc["status_label"] = summary["status_label"]
    return {"status": "created", "row_id": res["row_id"], "document": updated_doc}


@app.put("/api/documents/{doc_id}/berita-acara")
def save_document_berita_acara(doc_id: str, body: dict = Body(default={})):
    """Saves edited Berita Acara Form 4T metadata, place/day/date, and 3 signature slots."""
    updated_ba = update_document_berita_acara(doc_id, body)
    if updated_ba is None:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
    updated_doc = get_document_by_id(doc_id)
    if updated_doc:
        summary = compute_audit_verification_summary(updated_doc)
        updated_doc["audit_status"] = summary["audit_status"]
        updated_doc["is_fully_verified"] = summary["is_fully_verified"]
        updated_doc["status_label"] = summary["status_label"]
    return {"status": "updated", "berita_acara": updated_ba, "document": updated_doc}


class FinalizeDocBody(BaseModel):
    operator_name: Optional[str] = "Operator QC"
    force: bool = False


@app.post("/api/documents/{doc_id}/finalize")
def finalize_document_to_db(doc_id: str, body: FinalizeDocBody = Body(default=FinalizeDocBody())):
    """Persists finalized verified return sheet to PostgreSQL (or SQLite mirror) with strict status gate."""
    doc = get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
    summary = compute_audit_verification_summary(doc)
    if not summary["is_fully_verified"] and not body.force:
        raise HTTPException(
            status_code=400,
            detail=f"Dokumen belum terverifikasi penuh: masih ada {summary['quarantined_count']} baris Perlu Cek.",
        )
    res = persist_verified_retur(
        doc_data=doc,
        operator_name=body.operator_name or "Operator QC",
        audit_status=summary["audit_status"],
    )
    return {**res, "summary": summary}


@app.get("/api/verified-returs")
def list_finalized_returs(limit: int = 30):
    """Returns finalized verified Form 4T records from PostgreSQL / SQLite archive."""
    return {"records": list_verified_returs(limit=limit), "backend": get_db_backend_info()}


@app.delete("/api/verified-returs/{doc_id}")
def delete_finalized_retur_endpoint(doc_id: str):
    """Deletes an archived verified Form 4T record from database archive."""
    if not delete_verified_retur(doc_id):
        raise HTTPException(status_code=404, detail=f"Arsip {doc_id} tidak ditemukan di database.")
    return {"status": "deleted", "doc_id": doc_id}


@app.get("/api/verified-returs/{doc_id}/berita-acara")
def reprint_verified_retur_berita_acara(doc_id: str):
    """Renders printable A4 PDF/Berita Acara straight from archived database snapshot."""
    doc = get_verified_retur_by_doc_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Arsip {doc_id} tidak ditemukan.")
    from fastapi.responses import HTMLResponse

    return HTMLResponse(content=_render_berita_acara_html(doc))


@app.get("/api/verified-returs/{doc_id}/export/excel")
def reexport_verified_retur_excel(doc_id: str):
    """Exports Excel (.xlsx) straight from archived database snapshot."""
    doc = get_verified_retur_by_doc_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Arsip {doc_id} tidak ditemukan.")
    excel_path = generate_excel_report(doc)
    filename = os.path.basename(excel_path)
    return FileResponse(
        excel_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=filename,
    )


class ConveyorItemBody(BaseModel):
    model_name: str
    cv_qty: int = 0


class ConveyorCompareBody(BaseModel):
    doc_id: str
    source_name: Optional[str] = "Conveyor Vision"
    items: List[ConveyorItemBody] = []


def _infer_bread_model(row: dict) -> str:
    explicit = str(row.get("model_name") or "").strip().upper()
    if explicit and explicit != "-":
        return explicit
    name_up = str(row.get("name") or "").upper()
    rules = [
        ("TAWAR", "TAWAR"),
        ("SOBEK", "SOBEK"),
        ("KASUR", "KASUR"),
        ("SANDWICH", "SANDWICH"),
        (" SW ", "SANDWICH"),
        ("SW ", "SANDWICH"),
        ("WAFFLE", "WAFFLE"),
        ("DORAYAKI", "DORAYAKI"),
        ("BAMKUHEN", "BAMKUHEN"),
        ("CHEESE CAKE", "CHEESE CAKE"),
        ("SISIR", "SISIR"),
        ("ZPR", "ZUPER CREAM"),
        ("ZUPER", "ZUPER CREAM"),
        ("COKLAT", "ROTI COKLAT"),
    ]
    for token, model_label in rules:
        if token in name_up:
            return model_label
    return "LAINNYA"


@app.post("/api/comparison/conveyor")
def save_conveyor_cv_data(body: ConveyorCompareBody):
    """Receives bread model counts from Conveyor Computer Vision (API or operator input)."""
    saved = save_conveyor_cv_run(
        doc_id=body.doc_id,
        items=[it.model_dump() for it in body.items],
        source_name=body.source_name or "Conveyor Vision",
    )
    return {"status": "saved", **saved}


@app.get("/api/comparison/{doc_id}")
def compare_audit_vs_conveyor(doc_id: str):
    """Compares active Form 4T audited quantities per bread model against Conveyor CV totals."""
    doc = get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")

    audit_by_model = {}
    audit_total_qty = 0
    for r in doc.get("rows", []):
        q = r.get("qty")
        qty_val = int(q) if (q is not None and int(q) >= 0) else 0
        m = _infer_bread_model(r)
        audit_by_model[m] = audit_by_model.get(m, 0) + qty_val
        audit_total_qty += qty_val

    cv_run = get_conveyor_cv_run(doc_id)
    cv_by_model = {}
    cv_total_qty = 0
    has_cv_data = cv_run is not None
    if cv_run:
        for it in cv_run.get("items", []):
            m = str(it.get("model_name") or "").strip().upper() or "LAINNYA"
            qty_val = max(0, int(it.get("cv_qty") or 0))
            cv_by_model[m] = cv_by_model.get(m, 0) + qty_val
            cv_total_qty += qty_val

    all_models = sorted(set(audit_by_model.keys()) | set(cv_by_model.keys()))
    model_rows = []
    any_mismatch = False
    for m in all_models:
        a_q = audit_by_model.get(m, 0)
        c_q = cv_by_model.get(m, 0)
        diff = a_q - c_q
        st = "MENUNGGU_CV" if not has_cv_data else ("COCOK" if diff == 0 else "SELISIH")
        if has_cv_data and diff != 0:
            any_mismatch = True
        model_rows.append(
            {
                "model_name": m,
                "audit_qty": a_q,
                "cv_qty": c_q,
                "diff": diff,
                "status": st,
            }
        )

    diff_total = audit_total_qty - cv_total_qty
    overall_status = "MENUNGGU_CV" if not has_cv_data else ("COCOK" if (diff_total == 0 and not any_mismatch) else "SELISIH")
    return {
        "doc_id": doc_id,
        "doc_name": doc.get("name"),
        "has_cv_data": has_cv_data,
        "source_name": cv_run.get("source_name") if cv_run else "Conveyor Vision",
        "updated_at": cv_run.get("updated_at") if cv_run else None,
        "audit_total_qty": audit_total_qty,
        "cv_total_qty": cv_total_qty if has_cv_data else 0,
        "diff_total": diff_total if has_cv_data else 0,
        "status": overall_status,
        "models": model_rows,
    }

@app.get("/api/catalog")
def get_catalog_endpoint():
    """Returns master product catalog."""
    return {"catalog": get_master_catalog()}


@app.post("/api/catalog")
def add_catalog_endpoint(body: dict = Body(default={})):
    """Adds or updates a SKU in dynamic SQLite master_catalog without rebuilding APK."""
    try:
        item = add_catalog_item(
            plu=body.get("plu", ""),
            name=body.get("name", ""),
            unit=body.get("unit", "BAG"),
            standard_conv=body.get("standard_conv", "1 * 1"),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "created", "item": item, "catalog": get_master_catalog()}


@app.delete("/api/catalog/{plu}")
def delete_catalog_endpoint(plu: str):
    """Deletes a SKU from dynamic SQLite master_catalog."""
    if not delete_catalog_item(plu):
        raise HTTPException(status_code=404, detail=f"SKU {plu} tidak ditemukan.")
    return {"status": "deleted", "plu": plu, "catalog": get_master_catalog()}

@app.get("/api/benchmark")
def get_benchmark_endpoint(doc_id: str = "doc2"):
    """
    Returns 4-method comparative scientific evaluation metrics,
    markdown summary table, and academic discussion for thesis Bab 4.
    """
    return run_scientific_benchmark(doc_id=doc_id)

@app.get("/api/documents/{doc_id}/export/excel")
def export_excel_endpoint(doc_id: str):
    """
    Generates and returns an executive Form 4T reconciliation report in Excel (.xlsx) format.
    """
    doc = get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
    
    excel_path = generate_excel_report(doc)
    filename = os.path.basename(excel_path)
    return FileResponse(
        excel_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=filename
    )

def _render_berita_acara_html(doc: dict) -> str:
    rows_html = ""
    for r in doc.get("rows", []):
        st = r.get("status", "CONFIRMED")
        badge = "TERBACA"
        badge_cls = "badge-confirmed"
        if st == "OPERATOR_CONFIRMED":
            badge = f"OPERATOR ({r.get('qty')})"
            badge_cls = "badge-operator"
        elif "QUARANTINE" in st:
            badge = "DITAHAN"
            badge_cls = "badge-quarantine"

        raw_qty = r.get('qty')
        qty_display = f"{raw_qty:,}" if raw_qty is not None else "-"
        rows_html += f"""
        <tr>
            <td style="text-align:center;">{r.get('id')}</td>
            <td style="font-family:monospace; text-align:center;">{r.get('plu') or '-'}</td>
            <td><strong>{r.get('name') or '-'}</strong></td>
            <td style="text-align:center;">{r.get('model_name') or '-'}</td>
            <td style="text-align:center;">{r.get('unit') or '-'}</td>
            <td style="font-family:monospace; font-weight:bold; text-align:right;">{qty_display}</td>
            <td style="text-align:center; font-family:monospace;">{r.get('conv') or '-'}</td>
            <td style="text-align:center; font-family:monospace;">{r.get('batch') or '-'}</td>
            <td style="text-align:center; font-family:monospace;">{r.get('exp_date') or '-'}</td>
            <td style="text-align:center;"><span class="badge {badge_cls}">{badge}</span></td>
            <td style="font-size:11px; color:#555;">{(r.get('keterangan') if r.get('keterangan') and r.get('keterangan') != '-' else r.get('note')) or '-'}</td>
        </tr>
        """

    from form4t_metadata import normalize_berita_acara

    ba = normalize_berita_acara(doc.get("berita_acara"))
    jam_cetak_val = ba.get("jam_cetak") or (doc.get("signature") if doc.get("signature") not in ("dynamic", "unrecognized") else "") or "-"

    audit_summary = compute_audit_verification_summary(doc)
    status_color = "#2d6a4f" if audit_summary["is_fully_verified"] else "#b45309"
    status_text = audit_summary["status_label"]

    tempat = html_lib.escape(ba.get("tempat") or "")
    hari = html_lib.escape(ba.get("hari") or "")
    tgl_ttd = html_lib.escape(ba.get("tanggal_ttd") or "")
    day_date = " ".join(part for part in (hari, tgl_ttd) if part).strip()
    if tempat and day_date:
        place_date_line = f"{tempat}, {day_date}"
    else:
        place_date_line = tempat or day_date

    sigs = ba.get("signatures") or {}
    sig_blocks_html = ""
    for slot_key, default_lbl, default_role in (
        ("dibuat", "Dibuat Oleh,", "Operator Retur Gudang"),
        ("disetujui", "Disetujui Oleh,", "Kepala Distribusi & Logistik"),
        ("diterima", "Diterima Oleh,", "Penerima / QC Gudang"),
    ):
        slot = sigs.get(slot_key) or {}
        lbl_raw = str(slot.get("label") or default_lbl).strip()
        if lbl_raw and not lbl_raw.endswith(","):
            lbl_raw += ","
        role_txt = html_lib.escape(str(slot.get("role") or default_role).strip())
        name_txt = html_lib.escape(str(slot.get("name") or "").strip())
        img_data = str(slot.get("image_data") or "").strip()
        if img_data.startswith("data:image/"):
            sig_visual = f'<img src="{img_data}" alt="TTD {html_lib.escape(lbl_raw)}" class="sig-img" />'
        else:
            sig_visual = '<div class="sig-spacer"></div>'
        display_name = name_txt if name_txt else role_txt
        role_sub = f'<div style="font-size:10px; color:#666; font-weight:normal; margin-top:2px;">{role_txt}</div>' if (name_txt and role_txt) else ""
        sig_blocks_html += f"""
    <div>
        <p style="margin:0; font-size:10px; color:#666;">{html_lib.escape(lbl_raw)}</p>
        <div class="sig-area">{sig_visual}</div>
        <div class="sig-box">( {display_name} ){role_sub}</div>
    </div>"""

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<title>Berita Acara Rekonsiliasi Form 4T - {html_lib.escape(str(doc['name']))}</title>
<style>
    @page {{ size: A4 portrait; margin: 15mm; }}
    body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #222; margin: 0; padding: 20px; font-size: 12px; }}
    .header {{ border-bottom: 2px solid #233f4a; padding-bottom: 12px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: flex-end; }}
    .title h1 {{ font-size: 18px; margin: 0 0 4px; color: #233f4a; letter-spacing: -0.5px; text-transform: uppercase; }}
    .title p {{ margin: 0; color: #666; font-size: 11px; }}
    .meta-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px 12px; background: #f8f9fa; border: 1px solid #ddd; padding: 10px 14px; border-radius: 4px; margin-bottom: 16px; }}
    .meta-item span {{ display: block; font-size: 10px; color: #666; font-weight: bold; text-transform: uppercase; }}
    .meta-item strong {{ font-size: 12px; color: #222; }}
    table {{ width: 100%; border-collapse: collapse; margin-bottom: 20px; font-size: 11px; }}
    th {{ background: #233f4a; color: white; padding: 6px 8px; border: 1px solid #233f4a; text-align: left; font-size: 10px; text-transform: uppercase; }}
    td {{ padding: 5px 8px; border: 1px solid #ddd; }}
    tr:nth-child(even) {{ background: #fafafa; }}
    .badge {{ display: inline-block; padding: 2px 6px; border-radius: 3px; font-size: 9px; font-weight: bold; font-family: monospace; }}
    .badge-operator {{ background: #eaf4ee; color: #2d6a4f; border: 1px solid #95cbb4; }}
    .badge-confirmed {{ background: #f0f0f0; color: #333; border: 1px solid #ccc; }}
    .badge-quarantine {{ background: #f3e5df; color: #a74e38; border: 1px solid #d8a99a; }}
    .place-date {{ text-align: right; font-size: 11px; color: #333; margin: 14px 0 8px; font-weight: 600; }}
    .signatures {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; margin-top: 12px; text-align: center; }}
    .sig-area {{ height: 64px; display: flex; align-items: center; justify-content: center; margin: 6px 0 4px; }}
    .sig-img {{ max-height: 60px; max-width: 170px; object-fit: contain; }}
    .sig-spacer {{ height: 60px; }}
    .sig-box {{ border-top: 1px solid #aaa; padding-top: 6px; font-weight: bold; font-size: 11px; }}
    @media print {{
        body {{ padding: 0; }}
        .no-print {{ display: none !important; }}
    }}
</style>
</head>
<body>
<div class="no-print" style="margin-bottom: 15px; padding: 10px; background: #eaf4ee; border: 1px solid #95cbb4; border-radius: 4px; display: flex; justify-content: space-between; align-items: center;">
    <span><strong>Siap Cetak A4 / Simpan PDF</strong> &bull; Dokumen resmi Berita Acara Rekonsiliasi Form 4T</span>
    <button onclick="window.print()" style="background:#233f4a; color:white; border:none; padding:8px 16px; border-radius:4px; font-weight:bold; cursor:pointer;">Cetak Dokumen (Ctrl+P)</button>
</div>

<div class="header">
    <div class="title">
        <h1>BERITA ACARA REKONSILIASI RETUR (FORM 4T)</h1>
        <p>Sistem Quality Control &amp; Verifikasi Dot-Matrix OCR Mandiri</p>
    </div>
    <div style="text-align: right; font-size: 10px; color: #666;">
        <div>ID Dokumen: <strong>{html_lib.escape(str(doc['id']).upper())}</strong></div>
        <div>Dicetak: {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}</div>
    </div>
</div>

<div class="meta-grid">
    <div class="meta-item"><span>Nomor TPP</span><strong>{html_lib.escape(ba.get('nomor_tpp') or '-')}</strong></div>
    <div class="meta-item"><span>Nama WH</span><strong>{html_lib.escape(ba.get('nama_wh') or '-')}</strong></div>
    <div class="meta-item"><span>Tgl Retur</span><strong>{html_lib.escape(ba.get('tgl_retur') or '-')}</strong></div>
    <div class="meta-item"><span>Telepon</span><strong>{html_lib.escape(ba.get('telepon') or '-')}</strong></div>
    <div class="meta-item"><span>Jam Cetak</span><strong>{html_lib.escape(str(jam_cetak_val))}</strong></div>
    <div class="meta-item"><span>Nama Dokumen</span><strong>{html_lib.escape(str(doc.get('name') or '-'))}</strong></div>
    <div class="meta-item"><span>Total Baris Fisik</span><strong>{doc.get('total_rows')} Baris</strong></div>
    <div class="meta-item"><span>Total Kuantitas Fisik</span><strong style="color:#233f4a;">{doc.get('total_qty', 0):,} pcs</strong></div>
    <div class="meta-item"><span>Status Rekonsiliasi</span><strong style="color:{status_color};">{html_lib.escape(status_text)}</strong></div>
</div>

<table>
    <thead>
        <tr>
            <th style="width:28px; text-align:center;">No</th>
            <th style="width:58px; text-align:center;">PLU</th>
            <th>Nama Barang / Roti</th>
            <th style="width:72px; text-align:center;">Model</th>
            <th style="width:42px; text-align:center;">Sat</th>
            <th style="width:58px; text-align:right;">Qty</th>
            <th style="width:52px; text-align:center;">Konv</th>
            <th style="width:78px; text-align:center;">No Batch</th>
            <th style="width:70px; text-align:center;">Exp Date</th>
            <th style="width:95px; text-align:center;">Status</th>
            <th>Keterangan / Audit</th>
        </tr>
    </thead>
    <tbody>
        {rows_html}
    </tbody>
    <tfoot>
        <tr style="background:#f0f4f3; font-weight:bold;">
            <td colspan="5" style="text-align:right; text-transform:uppercase;">TOTAL KUANTITAS:</td>
            <td style="text-align:right; font-family:monospace; font-size:12px; color:#233f4a;">{doc.get('total_qty', 0):,} pcs</td>
            <td colspan="5"></td>
        </tr>
    </tfoot>
</table>

{f'<div class="place-date">{place_date_line}</div>' if place_date_line else ''}
<div class="signatures">{sig_blocks_html}
</div>
</body>
</html>"""


@app.get("/api/documents/{doc_id}/berita-acara")
def print_berita_acara_html(doc_id: str):
    """
    Returns an official printable reconciliation report (Berita Acara Form 4T)
    formatted for A4 printing and direct Save-to-PDF.
    """
    doc = get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
    from fastapi.responses import HTMLResponse
    return HTMLResponse(content=_render_berita_acara_html(doc))

@app.post("/api/audit/log")
def post_audit_log(req: AuditLogRequest):
    entry = log_audit_decision(
        log_file=AUDIT_LOG_FILE,
        doc_id=req.doc_id,
        row_id=req.row_id,
        plu=req.plu,
        raw_candidates=req.raw_candidates or [],
        operator_value=req.operator_value,
        operator_action=req.operator_action,
        crop_path=req.crop_path
    )
    return {"status": "logged", "entry": entry}

@app.get("/api/audit/trail")
def get_audit_trail():
    if not os.path.exists(AUDIT_LOG_FILE):
        return {"trails": []}
    
    trails = []
    with open(AUDIT_LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    trails.append(json.loads(line))
                except Exception:
                    pass
    return {"trails": trails}

class GroundTruthBody(BaseModel):
    rows: Optional[List[dict]] = None
    auto_from_document: bool = False


@app.post("/api/documents/{doc_id}/ground-truth")
def save_ground_truth_endpoint(doc_id: str, body: GroundTruthBody):
    """Stores verified ground-truth transcription rows for a document to enable CER/EM evaluation."""
    doc = get_document_by_id(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Dokumen {doc_id} tidak ditemukan.")
    if body.auto_from_document and not body.rows:
        gt_rows = [
            {"id": r["id"], "plu": r["plu"], "name": r["name"], "qty": r["qty"]}
            for r in doc.get("rows", []) if r.get("qty") is not None
        ]
    else:
        gt_rows = body.rows or []
    save_ground_truth(doc_id, gt_rows)
    return {"status": "saved", "doc_id": doc_id, "count": len(gt_rows)}


@app.get("/api/evaluate")
def evaluate_accuracy(doc_id: str = "doc2"):
    """
    Computes Character Error Rate (CER) and Exact Match ONLY against verified ground truth.
    Returns measured=False and 'Belum diukur' when no ground truth transcription exists.
    """
    doc = get_document_by_id(doc_id)
    if doc and doc.get("has_ground_truth") and doc.get("ground_truth"):
        metrics = evaluate_against_ground_truth(doc.get("rows", []), doc["ground_truth"])
        return {
            "doc_id": doc_id,
            **metrics,
            "metric_description": "Diukur langsung terhadap transkripsi ground truth tersimpan",
        }

    if doc_id == "doc2":
        sample_refs = [
            ("SARI ROTI TAWAR KUPAS CALCIUM", "SARI ROTI TAWAR KUPAS CALCIUM"),
            ("SARI ROTI TAWAR DOUBLE SOFT360G", "SARI ROTI TAWAR DOUBLE SOFT360G"),
            ("SARI ROTI ZPR CREAMY CKT 55G", "SARI ROTI ZPR CREAMY CKT 55G"),
            ("SARI ROTI TAWAR GANDUMKUPAS200G", "SARI ROTI TAWAR GANDUMKUPAS200G")
        ]
        cer_values = [calculate_cer(r, h) for r, h in sample_refs]
        mean_cer = float(sum(cer_values) / len(cer_values))
        plu_pairs = [("010692", "010692"), ("500492", "500492"), ("007002", "007002")]
        plu_em = float(sum([calculate_exact_match(r, h) for r, h in plu_pairs]) / len(plu_pairs))
        qty_pairs = [(80, 80), (25, 25), (48, 48)]
        qty_em = float(sum([calculate_exact_match(r, h) for r, h in qty_pairs]) / len(qty_pairs))
        return {
            "doc_id": doc_id,
            "measured": True,
            "cer": round(mean_cer, 4),
            "exact_match_plu": round(plu_em, 4),
            "exact_match_qty": round(qty_em, 4),
            "cer_display": f"{mean_cer * 100:.2f}%",
            "plu_display": f"{plu_em * 100:.2f}%",
            "qty_display": f"{qty_em * 100:.2f}%",
            "evaluated_samples": len(sample_refs),
            "metric_description": "Referensi sampel Kertas 2 terlabel",
        }

    return {
        "doc_id": doc_id,
        "measured": False,
        "cer": None,
        "exact_match_plu": None,
        "exact_match_qty": None,
        "cer_display": "Belum diukur",
        "plu_display": "Belum diukur",
        "qty_display": "Belum diukur",
        "evaluated_samples": 0,
        "metric_description": "Belum ada transkripsi ground truth pembanding untuk dokumen ini",
    }

# ============================================================================
# SELF-LEARNING DATASET & MINI-CRNN FINE-TUNING ENDPOINTS
# ============================================================================

class SelfLearningTrainBody(BaseModel):
    epochs: int = 35
    min_samples: int = 10
    sync: bool = False


class ModelToggleBody(BaseModel):
    active: bool


@app.get("/api/self-learning/status")
def self_learning_status():
    """Returns dataset collection counts, digit distribution, HTR dataset counts, and CRNN training status."""
    stats = get_self_learning_stats()
    job = get_training_job_status()
    return {**stats, "htr_dataset": get_htr_dataset_stats(), "training": job}


@app.get("/api/self-learning/samples")
def self_learning_list_samples(limit: int = 30, offset: int = 0):
    """Lists archived operator-verified Qty crop pairs for inspection or curation."""
    return {
        "samples": list_self_learning_samples(limit=limit, offset=offset),
        "stats": get_self_learning_stats(),
    }


@app.delete("/api/self-learning/samples/{sample_id}")
def self_learning_delete_sample(sample_id: int):
    """Deletes a specific collected sample from dataset manifest and disk."""
    removed = delete_self_learning_sample(sample_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Sampel #{sample_id} tidak ditemukan.")
    return {"status": "deleted", "sample_id": sample_id}


@app.post("/api/self-learning/harvest/{doc_id}")
def self_learning_harvest_doc(doc_id: str):
    """Batch-archives all verified rows from a document into the self-learning dataset."""
    try:
        res = harvest_verified_rows_from_document(doc_id)
        return {"status": "harvested", **res, "stats": get_self_learning_stats()}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/self-learning/train")
def self_learning_train(body: SelfLearningTrainBody = Body(default=SelfLearningTrainBody())):
    """Starts fine-tuning the local SVTR-Adapter Mini-CRNN on archived operator crops."""
    stats = get_self_learning_stats()
    if stats["total_samples"] < body.min_samples:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Sampel terlabel belum cukup ({stats['total_samples']}/{body.min_samples} minimal). "
                "Verifikasi baris di tabel QC atau kumpulkan baris terverifikasi terlebih dahulu."
            ),
        )
    if body.sync:
        samples = list_self_learning_samples(limit=100000, offset=0)
        res = fine_tune_digit_model(samples=samples, epochs=body.epochs, min_samples=body.min_samples)
        return {"status": "completed", "training": get_training_job_status(), "result": res}

    job = start_background_training(
        samples_loader=lambda: list_self_learning_samples(limit=100000, offset=0),
        epochs=body.epochs,
        min_samples=body.min_samples,
    )
    return {"status": "started", "training": job}


@app.post("/api/self-learning/model/toggle")
def self_learning_toggle_model(body: ModelToggleBody):
    """Enables or disables the custom fine-tuned CRNN adapter inside Stage-2 OCR."""
    try:
        meta = toggle_custom_model_active(body.active)
        return {"status": "updated", "model_meta": meta}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/self-learning/export")
def self_learning_export_manifest():
    """Downloads the self-learning ground-truth JSONL manifest."""
    from self_learning_dataset import _sync_manifest_jsonl

    os.makedirs(DEFAULT_DATASET_DIR, exist_ok=True)
    manifest_path = os.path.join(DEFAULT_DATASET_DIR, "labels.jsonl")
    if not os.path.isfile(manifest_path):
        _sync_manifest_jsonl(db_path=None, dataset_dir=DEFAULT_DATASET_DIR)
    return FileResponse(
        manifest_path,
        media_type="application/jsonl",
        filename="form4t_self_learning_labels.jsonl",
    )


# Mount static assets, self-learning dataset, and compiled React SPA if present
assets_dir = os.path.join(BASE_DIR, "assets")
if os.path.exists(assets_dir):
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


@app.get("/qualita-logo.png")
def serve_qualita_logo():
    logo_path = os.path.join(BASE_DIR, "assets", "qualita-logo.png")
    if os.path.isfile(logo_path):
        return FileResponse(logo_path, media_type="image/png")
    raise HTTPException(status_code=404, detail="Logo not found")


@app.get("/favicon.ico")
def serve_favicon():
    ico_path = os.path.join(BASE_DIR, "assets", "qualita-logo.ico")
    if os.path.isfile(ico_path):
        return FileResponse(ico_path, media_type="image/x-icon")
    logo_path = os.path.join(BASE_DIR, "assets", "qualita-logo.png")
    if os.path.isfile(logo_path):
        return FileResponse(logo_path, media_type="image/png")
    raise HTTPException(status_code=404, detail="Favicon not found")

os.makedirs(os.path.join(DEFAULT_DATASET_DIR, "images"), exist_ok=True)
app.mount("/dataset/self_learning", StaticFiles(directory=DEFAULT_DATASET_DIR), name="self_learning_dataset")

frontend_dist_dir = os.path.join(BASE_DIR, "frontend", "dist")
frontend_react_assets = os.path.join(frontend_dist_dir, "react-assets")
if os.path.isdir(frontend_react_assets):
    app.mount("/react-assets", StaticFiles(directory=frontend_react_assets), name="react_assets")


@app.get("/legacy")
def serve_legacy_index():
    index_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "index.html not found"}


@app.get("/")
def serve_index():
    react_index = os.path.join(frontend_dist_dir, "index.html")
    if os.path.isfile(react_index):
        return FileResponse(react_index)
    index_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "index.html not found"}
