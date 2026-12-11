import React, { useEffect, useRef, useState } from "react";
import { ChevronLeft, Check, ChevronRight, ChevronDown, ChevronUp, Plus, X } from "lucide-react";

/**
 * Compact 1-Screen Kiosk Quick Audit Editor (`Baris #N`):
 * Keeps primary fields (PLU, Nama Roti, Qty Fisik) + Verifikasi button ALWAYS visible
 * on Telco C50H 720p/600p screens with ZERO scrolling; secondary fields live in a toggle.
 */
export default function QuickAuditPanel({ row, onSaveAndNext, onPrevRow, onAddRow, saving, quarCount = 0 }) {
  const [showDetails, setShowDetails] = useState(false);
  const [showAddModal, setShowAddModal] = useState(false);
  const [newRow, setNewRow] = useState({ plu: "-", name: "", qty: "", unit: "BAG" });
  const [form, setForm] = useState({
    plu: "-",
    name: "-",
    model_name: "-",
    unit: "BAG",
    qty: "",
    conv: "-",
    batch: "-",
    exp_date: "-",
    keterangan: "-",
  });

  useEffect(() => {
    if (!row) return;
    setForm({
      plu: row.plu || "-",
      name: row.name || "-",
      model_name: row.model_name || "-",
      unit: row.unit || "-",
      qty: row.qty !== null && row.qty !== undefined ? String(row.qty) : "",
      conv: row.conv || "-",
      batch: row.batch || "-",
      exp_date: row.exp_date || "-",
      keterangan: row.keterangan || "-",
    });
  }, [row]);

  if (!row) {
    return (
      <div className="quick-audit" style={{ color: "var(--muted)", textAlign: "center", padding: 16, fontSize: 14 }}>
        Pilih baris di tabel untuk memeriksa.
      </div>
    );
  }

  const rid = row.row_id || row.id;
  const isQuar = String(row.status || "").includes("QUARANTINE") || row.qty === null;
  const isHtr = Boolean(row.htr_used || String(row.note || "").includes("HTR"));
  const cands = Array.isArray(row.candidates) ? row.candidates.filter((c) => c !== null && c !== undefined) : [];

  const handleAddSubmit = async (e) => {
    e.preventDefault();
    if (!onAddRow || !newRow.name.trim()) return;
    const qtyNum = newRow.qty === "" ? null : parseInt(newRow.qty, 10);
    await onAddRow({
      plu: newRow.plu.trim() || "-",
      name: newRow.name.trim().toUpperCase(),
      qty: isNaN(qtyNum) ? null : qtyNum,
      unit: newRow.unit.trim().toUpperCase() || "BAG",
    });
    setNewRow({ plu: "-", name: "", qty: "", unit: "BAG" });
    setShowAddModal(false);
  };

  const holdTimerRef = useRef(null);
  const holdIntervalRef = useRef(null);

  const stopHold = () => {
    if (holdTimerRef.current) {
      clearTimeout(holdTimerRef.current);
      holdTimerRef.current = null;
    }
    if (holdIntervalRef.current) {
      clearInterval(holdIntervalRef.current);
      holdIntervalRef.current = null;
    }
  };

  useEffect(() => () => stopHold(), []);

  const stepQty = (delta) => {
    setForm((f) => {
      const cur = parseInt(f.qty, 10);
      const next = isNaN(cur) ? Math.max(0, delta) : Math.max(0, cur + delta);
      return { ...f, qty: String(next) };
    });
  };

  const startHoldStep = (delta) => {
    stopHold();
    stepQty(delta);
    holdTimerRef.current = setTimeout(() => {
      holdIntervalRef.current = setInterval(() => stepQty(delta), 85);
    }, 320);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    const qtyNum = form.qty === "" ? null : parseInt(form.qty, 10);
    onSaveAndNext(rid, {
      ...form,
      qty: isNaN(qtyNum) ? null : qtyNum,
    });
  };

  return (
    <form className="quick-audit" onSubmit={handleSubmit} style={{ padding: "8px 12px", gap: 7 }}>
      {/* Header Row: Title + Status + Quick Candidates + Detail Toggle */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
        <div key={rid} className="row-switch-in" style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <strong style={{ fontSize: 14 }}>Audit Cepat: Baris #{rid}</strong>
          <span className={`badge ${isQuar ? "badge-amber" : "badge-emerald"}`}>
            {isQuar ? (isHtr ? "Perlu Cek (HTR)" : "Perlu Cek") : "OK"}
          </span>
        </div>

        <div key={rid} className="row-switch-in" style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {onAddRow && (
            <button
              type="button"
              className="btn"
              style={{ minHeight: 28, padding: "2px 8px", fontSize: 11 }}
              onClick={() => setShowAddModal(true)}
            >
              <Plus size={13} />
              <span>Tambah Baris</span>
            </button>
          )}
          {cands.length > 0 && (
            <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
              <span style={{ fontSize: 11, fontWeight: 700, color: "var(--muted)" }}>Pilihan:</span>
              {cands.slice(0, 3).map((cand) => (
                <button
                  key={cand}
                  type="button"
                  className={`tool-btn mono ${String(cand) === form.qty ? "is-active" : ""}`}
                  style={{ minHeight: 28, padding: "2px 10px", fontSize: 12 }}
                  onClick={() => setForm((f) => ({ ...f, qty: String(cand) }))}
                >
                  {Number(cand).toLocaleString("id-ID")}
                </button>
              ))}
            </div>
          )}

          <button
            type="button"
            className="btn"
            style={{ minHeight: 28, padding: "2px 8px", fontSize: 11 }}
            onClick={() => setShowDetails((v) => !v)}
          >
            <span>Detail</span>
            {showDetails ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
        </div>
      </div>

      {/* Compact Row + Qty Crop Strip */}
      {(row.row_crop_url || row.qty_crop_url) && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            background: "var(--surface-alt)",
            border: "1px solid var(--line)",
            borderRadius: 6,
            padding: "3px 8px",
          }}
        >
          {row.row_crop_url && (
            <img
              src={`/${row.row_crop_url.replace(/^\//, "")}`}
              alt={`Crop baris ${rid}`}
              style={{ maxHeight: 28, maxWidth: "76%", objectFit: "contain", borderRadius: 4, background: "#fff" }}
            />
          )}
          {row.qty_crop_url && (
            <img
              src={`/${row.qty_crop_url.replace(/^\//, "")}`}
              alt={`Crop qty ${rid}`}
              className="pixelated"
              style={{
                maxHeight: 28,
                marginLeft: "auto",
                objectFit: "contain",
                border: "1px solid var(--line)",
                borderRadius: 4,
                background: "#fff",
              }}
            />
          )}
        </div>
      )}

      {/* Primary Single-Row Fields: PLU | Nama Roti | Qty Fisik */}
      <div className="field-grid" style={{ gap: 6 }}>
        <div>
          <label className="field-label" style={{ fontSize: 11, marginBottom: 2 }}>PLU</label>
          <input
            className="field-input mono"
            style={{ minHeight: 36, padding: "4px 8px", fontSize: 13 }}
            value={form.plu}
            onChange={(e) => setForm((f) => ({ ...f, plu: e.target.value }))}
          />
        </div>

        <div style={{ gridColumn: "span 2" }}>
          <label className="field-label" style={{ fontSize: 11, marginBottom: 2 }}>Nama Roti</label>
          <input
            className="field-input"
            style={{ minHeight: 36, padding: "4px 8px", fontSize: 13 }}
            value={form.name}
            onChange={(e) => setForm((f) => ({ ...f, name: e.target.value }))}
          />
        </div>

        <div>
          <label className="field-label" style={{ fontSize: 11, marginBottom: 2, display: "flex", alignItems: "center", gap: 4 }}>
            <span>Qty Fisik</span>
            {form.qty === "" && <span className="anim-arrow-right" style={{ color: "var(--amber)", fontWeight: 900 }} aria-hidden="true">↓</span>}
          </label>
          <div className="qty-stepper">
            <button type="button" className="stepper-btn" style={{ minHeight: 36, width: 34 }} onPointerDown={() => startHoldStep(-1)} onPointerUp={stopHold} onPointerLeave={stopHold} onPointerCancel={stopHold} aria-label="Kurangi Qty">
              -
            </button>
            <input
              type="number"
              min="0"
              className="field-input mono"
              style={{ minHeight: 36, textAlign: "center", fontSize: 15, fontWeight: 800, padding: "2px 4px" }}
              value={form.qty}
              placeholder="—"
              onChange={(e) => setForm((f) => ({ ...f, qty: e.target.value }))}
            />
            <button type="button" className="stepper-btn" style={{ minHeight: 36, width: 34 }} onPointerDown={() => startHoldStep(1)} onPointerUp={stopHold} onPointerLeave={stopHold} onPointerCancel={stopHold} aria-label="Tambah Qty">
              +
            </button>
          </div>
        </div>
      </div>

      {/* Collapsible Secondary Fields (Hidden by default so Verifikasi ALWAYS fits 1 screen) */}
      {showDetails && (
        <div className="field-grid" style={{ gap: 6 }}>
          <div>
            <label className="field-label" style={{ fontSize: 11, marginBottom: 2 }}>Satuan</label>
            <input
              className="field-input"
              style={{ minHeight: 32, padding: "3px 8px", fontSize: 12 }}
              value={form.unit}
              onChange={(e) => setForm((f) => ({ ...f, unit: e.target.value }))}
            />
          </div>
          <div>
            <label className="field-label" style={{ fontSize: 11, marginBottom: 2 }}>Konversi</label>
            <input
              className="field-input mono"
              style={{ minHeight: 32, padding: "3px 8px", fontSize: 12 }}
              value={form.conv}
              onChange={(e) => setForm((f) => ({ ...f, conv: e.target.value }))}
            />
          </div>
          <div>
            <label className="field-label" style={{ fontSize: 11, marginBottom: 2 }}>No Batch</label>
            <input
              className="field-input mono"
              style={{ minHeight: 32, padding: "3px 8px", fontSize: 12 }}
              value={form.batch}
              onChange={(e) => setForm((f) => ({ ...f, batch: e.target.value }))}
            />
          </div>
          <div>
            <label className="field-label" style={{ fontSize: 11, marginBottom: 2 }}>Exp Date</label>
            <input
              className="field-input mono"
              style={{ minHeight: 32, padding: "3px 8px", fontSize: 12 }}
              value={form.exp_date}
              onChange={(e) => setForm((f) => ({ ...f, exp_date: e.target.value }))}
            />
          </div>
          <div style={{ gridColumn: "span 2" }}>
            <label className="field-label" style={{ fontSize: 11, marginBottom: 2 }}>Nama Model</label>
            <input
              className="field-input"
              style={{ minHeight: 32, padding: "3px 8px", fontSize: 12 }}
              value={form.model_name}
              onChange={(e) => setForm((f) => ({ ...f, model_name: e.target.value }))}
            />
          </div>
          <div style={{ gridColumn: "span 2" }}>
            <label className="field-label" style={{ fontSize: 11, marginBottom: 2 }}>Keterangan</label>
            <input
              className="field-input"
              style={{ minHeight: 32, padding: "3px 8px", fontSize: 12 }}
              value={form.keterangan}
              onChange={(e) => setForm((f) => ({ ...f, keterangan: e.target.value }))}
            />
          </div>
        </div>
      )}

      {/* Primary Action Bar — ALWAYS visible on 1 screen without scrolling */}
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 2 }}>
        <button type="button" className="btn" style={{ minHeight: 42, padding: "6px 14px", fontSize: 13 }} onClick={onPrevRow}>
          <ChevronLeft size={16} />
          <span>Sebelumnya</span>
        </button>

        <button
          type="submit"
          disabled={saving}
          className="btn btn-emerald"
          style={{ flex: 1, minHeight: 42, fontSize: 15, letterSpacing: "0.02em" }}
        >
          <Check size={18} />
          <span>
            {saving
              ? "MENYIMPAN..."
              : quarCount === 0 || (quarCount === 1 && isQuar)
              ? "VERIFIKASI & KE BERITA ACARA"
              : "VERIFIKASI & LANJUT"}
          </span>
          <span className={form.qty !== "" ? "anim-arrow-right" : ""}><ChevronRight size={18} /></span>
        </button>
      </div>

      {showAddModal && (
        <div className="modal-backdrop" onClick={() => setShowAddModal(false)}>
          <div className="modal-box" style={{ maxWidth: 420 }} onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 12 }}>
              <strong style={{ fontSize: 16 }}>+ Tambah Baris Manual / Tulisan Tangan</strong>
              <button type="button" className="btn" style={{ minHeight: 32, padding: "4px 8px" }} onClick={() => setShowAddModal(false)}>
                <X size={15} />
              </button>
            </div>
            <div style={{ display: "grid", gap: 10 }}>
              <div>
                <label className="field-label">Nama Roti / Varian Baru *</label>
                <input
                  className="field-input"
                  placeholder="Contoh: ROTI BARU COKLAT"
                  value={newRow.name}
                  onChange={(e) => setNewRow((r) => ({ ...r, name: e.target.value }))}
                  autoFocus
                />
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8 }}>
                <div>
                  <label className="field-label">PLU</label>
                  <input
                    className="field-input mono"
                    value={newRow.plu}
                    onChange={(e) => setNewRow((r) => ({ ...r, plu: e.target.value }))}
                  />
                </div>
                <div>
                  <label className="field-label">Qty Fisik</label>
                  <input
                    type="number"
                    min="0"
                    className="field-input mono"
                    placeholder="0"
                    value={newRow.qty}
                    onChange={(e) => setNewRow((r) => ({ ...r, qty: e.target.value }))}
                  />
                </div>
                <div>
                  <label className="field-label">Satuan</label>
                  <input
                    className="field-input"
                    value={newRow.unit}
                    onChange={(e) => setNewRow((r) => ({ ...r, unit: e.target.value }))}
                  />
                </div>
              </div>
              <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 6 }}>
                <button type="button" className="btn" onClick={() => setShowAddModal(false)}>Batal</button>
                <button
                  type="button"
                  className="btn btn-emerald"
                  disabled={!newRow.name.trim() || saving}
                  onClick={handleAddSubmit}
                >
                  <Plus size={15} />
                  <span>Simpan Baris</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </form>
  );
}
