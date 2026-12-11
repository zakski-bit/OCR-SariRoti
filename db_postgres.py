"""
PostgreSQL + SQLite Dual Persistence Adapter for Finalized Verified Return Documents.

Uses `psycopg2` directly against PostgreSQL whenever `DATABASE_URL` (e.g.
`postgresql://user:pass@localhost:5432/baca_retur`) is configured and reachable,
with clean schema auto-migration for `verified_returs`. Falls back seamlessly to
the local SQLite `verified_returs` table when running standalone without Postgres.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from database import DEFAULT_DB_PATH, get_connection, init_db


def get_postgres_dsn(override_dsn: Optional[str] = None) -> str:
    dsn = (override_dsn if override_dsn is not None else os.environ.get("DATABASE_URL", "")).strip()
    if dsn.startswith("postgres://") or dsn.startswith("postgresql://"):
        return dsn
    return ""


def get_db_backend_info(dsn_override: Optional[str] = None) -> Dict[str, Any]:
    dsn = get_postgres_dsn(dsn_override)
    if not dsn:
        return {
            "engine": "SQLITE_LOCAL",
            "postgres_configured": False,
            "postgres_connected": False,
            "label": "SQLite Lokal (Siap PostgreSQL via DATABASE_URL)",
        }

    try:
        import psycopg2

        conn = psycopg2.connect(dsn, connect_timeout=3)
        conn.close()
        return {
            "engine": "POSTGRESQL",
            "postgres_configured": True,
            "postgres_connected": True,
            "label": "PostgreSQL Terhubung",
        }
    except Exception as exc:
        return {
            "engine": "SQLITE_FALLBACK",
            "postgres_configured": True,
            "postgres_connected": False,
            "error": str(exc),
            "label": f"Fallback SQLite (Postgres unreachable: {exc})",
        }


def _ensure_postgres_tables(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS verified_returs (
                id SERIAL PRIMARY KEY,
                doc_id TEXT UNIQUE NOT NULL,
                doc_name TEXT NOT NULL,
                operator_name TEXT DEFAULT 'Operator QC',
                signature TEXT DEFAULT '-',
                total_rows INTEGER DEFAULT 0,
                total_qty INTEGER DEFAULT 0,
                audit_status TEXT DEFAULT 'VERIFIED',
                rows_json JSONB NOT NULL,
                berita_acara_json TEXT DEFAULT '',
                verified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        cur.execute("ALTER TABLE verified_returs ADD COLUMN IF NOT EXISTS berita_acara_json TEXT DEFAULT '';")
    conn.commit()


def persist_verified_retur(
    doc_data: Dict[str, Any],
    operator_name: str = "Operator QC",
    audit_status: str = "VERIFIED",
    dsn_override: Optional[str] = None,
    sqlite_db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Archive a completed/verified Form 4T document snapshot into `verified_returs`.
    Writes to PostgreSQL first if configured & reachable, and mirrors cleanly to SQLite.
    """
    doc_id = str(doc_data.get("doc_id") or doc_data.get("id") or "")
    if not doc_id:
        raise ValueError("doc_id is required to finalize document")

    from form4t_metadata import normalize_berita_acara

    doc_name = str(doc_data.get("name") or doc_id)
    sig = str(doc_data.get("signature") or "-")
    rows = doc_data.get("rows") or []
    total_rows = int(doc_data.get("total_rows", len(rows)))
    total_qty = sum(int(r["qty"]) for r in rows if r.get("qty") is not None and int(r["qty"]) >= 0)
    rows_json = json.dumps(rows, ensure_ascii=False)
    ba_json = json.dumps(normalize_berita_acara(doc_data.get("berita_acara")), ensure_ascii=False)
    op_name = str(operator_name or "Operator QC").strip() or "Operator QC"

    # 1. Mirror in SQLite `verified_returs`
    db_file = sqlite_db_path or DEFAULT_DB_PATH
    init_db(db_file)
    conn = get_connection(db_file)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO verified_returs
        (doc_id, doc_name, operator_name, signature, total_rows, total_qty, audit_status, rows_json, berita_acara_json, verified_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(doc_id) DO UPDATE SET
            doc_name = excluded.doc_name,
            operator_name = excluded.operator_name,
            signature = excluded.signature,
            total_rows = excluded.total_rows,
            total_qty = excluded.total_qty,
            audit_status = excluded.audit_status,
            rows_json = excluded.rows_json,
            berita_acara_json = excluded.berita_acara_json,
            verified_at = CURRENT_TIMESTAMP
        """,
        (doc_id, doc_name, op_name, sig, total_rows, total_qty, audit_status, rows_json, ba_json),
    )
    conn.commit()
    conn.close()

    # 2. If PostgreSQL DSN configured, upsert into PostgreSQL as primary warehouse DB
    dsn = get_postgres_dsn(dsn_override)
    backend_used = "sqlite"
    pg_error = None
    if dsn:
        try:
            import psycopg2

            pg_conn = psycopg2.connect(dsn, connect_timeout=4)
            _ensure_postgres_tables(pg_conn)
            with pg_conn.cursor() as pcur:
                pcur.execute(
                    """
                    INSERT INTO verified_returs
                    (doc_id, doc_name, operator_name, signature, total_rows, total_qty, audit_status, rows_json, berita_acara_json, verified_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, CURRENT_TIMESTAMP)
                    ON CONFLICT (doc_id) DO UPDATE SET
                        doc_name = EXCLUDED.doc_name,
                        operator_name = EXCLUDED.operator_name,
                        signature = EXCLUDED.signature,
                        total_rows = EXCLUDED.total_rows,
                        total_qty = EXCLUDED.total_qty,
                        audit_status = EXCLUDED.audit_status,
                        rows_json = EXCLUDED.rows_json,
                        berita_acara_json = EXCLUDED.berita_acara_json,
                        verified_at = CURRENT_TIMESTAMP;
                    """,
                    (doc_id, doc_name, op_name, sig, total_rows, total_qty, audit_status, rows_json, ba_json),
                )
            pg_conn.commit()
            pg_conn.close()
            backend_used = "postgresql"
        except Exception as exc:
            pg_error = str(exc)

    return {
        "status": "finalized",
        "doc_id": doc_id,
        "operator_name": op_name,
        "audit_status": audit_status,
        "total_rows": total_rows,
        "total_qty": total_qty,
        "backend": backend_used,
        "postgres_error": pg_error,
    }


def list_verified_returs(
    limit: int = 30,
    dsn_override: Optional[str] = None,
    sqlite_db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    dsn = get_postgres_dsn(dsn_override)
    if dsn:
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            pg_conn = psycopg2.connect(dsn, connect_timeout=3)
            _ensure_postgres_tables(pg_conn)
            with pg_conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT doc_id, doc_name, operator_name, signature, total_rows, total_qty, audit_status, verified_at FROM verified_returs ORDER BY verified_at DESC LIMIT %s",
                    (int(limit),),
                )
                rows = [dict(r) for r in cur.fetchall()]
            pg_conn.close()
            return rows
        except Exception:
            pass

    db_file = sqlite_db_path or DEFAULT_DB_PATH
    init_db(db_file)
    conn = get_connection(db_file)
    cur = conn.cursor()
    cur.execute(
        "SELECT doc_id, doc_name, operator_name, signature, total_rows, total_qty, audit_status, verified_at FROM verified_returs ORDER BY verified_at DESC LIMIT ?",
        (int(limit),),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_verified_retur_by_doc_id(
    doc_id: str,
    dsn_override: Optional[str] = None,
    sqlite_db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Returns full archived document payload for re-printing PDF or re-exporting Excel."""
    record = None
    dsn = get_postgres_dsn(dsn_override)
    if dsn:
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor

            pg_conn = psycopg2.connect(dsn, connect_timeout=3)
            _ensure_postgres_tables(pg_conn)
            with pg_conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT doc_id, doc_name, operator_name, signature, total_rows, total_qty, audit_status, rows_json, berita_acara_json, verified_at FROM verified_returs WHERE doc_id = %s",
                    (doc_id,),
                )
                row = cur.fetchone()
                if row:
                    record = dict(row)
            pg_conn.close()
        except Exception:
            record = None

    if record is None:
        db_file = sqlite_db_path or DEFAULT_DB_PATH
        init_db(db_file)
        conn = get_connection(db_file)
        cur = conn.cursor()
        cur.execute(
            "SELECT doc_id, doc_name, operator_name, signature, total_rows, total_qty, audit_status, rows_json, berita_acara_json, verified_at FROM verified_returs WHERE doc_id = ?",
            (doc_id,),
        )
        row = cur.fetchone()
        conn.close()
        if row:
            record = dict(row)

    if not record:
        return None

    rows_val = record.get("rows_json")
    if isinstance(rows_val, str):
        try:
            rows_list = json.loads(rows_val)
        except Exception:
            rows_list = []
    elif isinstance(rows_val, list):
        rows_list = rows_val
    else:
        rows_list = []

    from form4t_metadata import normalize_berita_acara

    ba_raw = record.get("berita_acara_json")
    try:
        ba_dict = json.loads(ba_raw) if isinstance(ba_raw, str) and ba_raw.strip() else (ba_raw if isinstance(ba_raw, dict) else {})
    except Exception:
        ba_dict = {}

    quar_cnt = sum(
        1 for r in rows_list if "QUARANTINE" in str(r.get("status", "")) or r.get("qty") is None
    )
    return {
        "id": record["doc_id"],
        "doc_id": record["doc_id"],
        "name": record["doc_name"],
        "operator_name": record.get("operator_name") or "Operator QC",
        "signature": record.get("signature") or "-",
        "total_rows": int(record.get("total_rows") or len(rows_list)),
        "total_qty": int(record.get("total_qty") or 0),
        "quarantined_count": quar_cnt,
        "audit_status": record.get("audit_status") or "VERIFIED",
        "berita_acara": normalize_berita_acara(ba_dict),
        "rows": rows_list,
        "verified_at": str(record.get("verified_at") or ""),
    }


def delete_verified_retur(
    doc_id: str,
    dsn_override: Optional[str] = None,
    sqlite_db_path: Optional[str] = None,
) -> bool:
    """Deletes an archived verified return record from PostgreSQL (if active) and SQLite."""
    deleted_pg = False
    dsn = get_postgres_dsn(dsn_override)
    if dsn:
        try:
            import psycopg2

            pg_conn = psycopg2.connect(dsn, connect_timeout=3)
            _ensure_postgres_tables(pg_conn)
            with pg_conn.cursor() as cur:
                cur.execute("DELETE FROM verified_returs WHERE doc_id = %s", (doc_id,))
                deleted_pg = cur.rowcount > 0
            pg_conn.commit()
            pg_conn.close()
        except Exception:
            pass

    db_file = sqlite_db_path or DEFAULT_DB_PATH
    init_db(db_file)
    conn = get_connection(db_file)
    cur = conn.cursor()
    cur.execute("DELETE FROM verified_returs WHERE doc_id = ?", (doc_id,))
    deleted_sqlite = cur.rowcount > 0
    conn.commit()
    conn.close()
    return bool(deleted_pg or deleted_sqlite)
