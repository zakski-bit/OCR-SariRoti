import React, { useEffect, useRef, useState } from "react";
import {
  PenTool,
  Upload,
  Trash2,
  RotateCcw,
  Save,
  Printer,
  FileSpreadsheet,
  Calendar,
  X,
  Check,
  ScanLine,
} from "lucide-react";

const SLOT_ORDER = [
  { key: "dibuat", label: "Dibuat Oleh", defaultRole: "Operator Retur Gudang" },
  { key: "disetujui", label: "Disetujui Oleh", defaultRole: "Kepala Distribusi & Logistik" },
  { key: "diterima", label: "Diterima Oleh", defaultRole: "Penerima / QC Gudang" },
];

export function normalizeBeritaAcaraClient(raw, fallbackSignature = "") {
  const sigs = raw?.signatures || {};
  const mappedSigs = {};
  for (const item of SLOT_ORDER) {
    const s = sigs[item.key] || {};
    mappedSigs[item.key] = {
      label: s.label || item.label,
      role: s.role !== undefined && s.role !== null ? String(s.role) : item.defaultRole,
      name: String(s.name || ""),
      image_data: String(s.image_data || ""),
    };
  }
  const sigFallback =
    fallbackSignature && !["dynamic", "unrecognized", "-"].includes(String(fallbackSignature).trim())
      ? String(fallbackSignature).trim()
      : "";
  return {
    nomor_tpp: String(raw?.nomor_tpp || ""),
    nama_wh: String(raw?.nama_wh || ""),
    tgl_retur: String(raw?.tgl_retur || ""),
    telepon: String(raw?.telepon || ""),
    jam_cetak: String(raw?.jam_cetak || sigFallback || ""),
    tempat: String(raw?.tempat || ""),
    hari: String(raw?.hari || ""),
    tanggal_ttd: String(raw?.tanggal_ttd || ""),
    signatures: mappedSigs,
  };
}

function SignaturePadModal({ open, slotTitle, onClose, onSave }) {
  const canvasRef = useRef(null);
  const drawingRef = useRef(false);
  const hasStrokeRef = useRef(false);
  const [hasStroke, setHasStroke] = useState(false);

  useEffect(() => {
    if (!open) return;
    hasStrokeRef.current = false;
    setHasStroke(false);
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }, [open]);

  if (!open) return null;

  const getPoint = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / Math.max(rect.width, 1);
    const scaleY = canvas.height / Math.max(rect.height, 1);
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const handlePointerDown = (e) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.setPointerCapture?.(e.pointerId);
    const ctx = canvas.getContext("2d");
    const pt = getPoint(e);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = 3.2;
    ctx.strokeStyle = "#0f172a";
    ctx.beginPath();
    ctx.moveTo(pt.x, pt.y);
    ctx.lineTo(pt.x + 0.1, pt.y + 0.1);
    ctx.stroke();
    drawingRef.current = true;
    hasStrokeRef.current = true;
    setHasStroke(true);
  };

  const handlePointerMove = (e) => {
    if (!drawingRef.current) return;
    e.preventDefault();
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const pt = getPoint(e);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
  };

  const handlePointerUp = () => {
    drawingRef.current = false;
  };

  const handleClear = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    hasStrokeRef.current = false;
    setHasStroke(false);
  };

  const handleApply = () => {
    const canvas = canvasRef.current;
    if (!canvas || !hasStrokeRef.current) {
      onClose();
      return;
    }
    onSave(canvas.toDataURL("image/png"));
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label={`Kanvas TTD ${slotTitle}`}>
      <div className="modal-box" style={{ maxWidth: 500, width: "100%", padding: 18, borderRadius: 16 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div
              style={{
                width: 36,
                height: 36,
                borderRadius: 10,
                background: "#e6f5f2",
                border: "1px solid #a7f3d0",
                display: "grid",
                placeItems: "center",
              }}
            >
              <PenTool size={18} color="#0f766e" />
            </div>
            <div>
              <strong style={{ fontSize: 16 }}>Tanda Tangan • {slotTitle}</strong>
              <div style={{ fontSize: 12.5, color: "var(--muted)" }}>Tulis langsung di area putih.</div>
            </div>
          </div>
          <button type="button" className="btn" style={{ minHeight: 36, padding: "4px 10px" }} onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div
          style={{
            border: "2px dashed var(--line)",
            borderRadius: 10,
            background: "#ffffff",
            overflow: "hidden",
            touchAction: "none",
          }}
        >
          <canvas
            ref={canvasRef}
            width={460}
            height={175}
            style={{ width: "100%", height: 175, display: "block", cursor: "crosshair" }}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          />
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginTop: 12, flexWrap: "wrap" }}>
          <button type="button" className="btn" onClick={handleClear}>
            <Trash2 size={15} />
            <span>Ulangi</span>
          </button>
          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>
              Batal
            </button>
            <button type="button" className="btn btn-primary" disabled={!hasStroke} onClick={handleApply}>
              <Check size={16} />
              <span>Pakai TTD</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function BeritaAcaraPanel({
  activeDoc,
  activeDocId,
  onDocUpdated,
  onExportAttempt,
  onToast,
  onSwitchScanTab,
}) {
  const [draft, setDraft] = useState(() => normalizeBeritaAcaraClient(activeDoc?.berita_acara, activeDoc?.signature));
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [padSlotKey, setPadSlotKey] = useState(null);
  const initialExtractedRef = useRef(null);
  const uploadInputRefs = useRef({});

  useEffect(() => {
    const normalized = normalizeBeritaAcaraClient(activeDoc?.berita_acara, activeDoc?.signature);
    setDraft(normalized);
    setDirty(false);
    if (activeDocId && initialExtractedRef.current?.docId !== activeDocId) {
      initialExtractedRef.current = { docId: activeDocId, data: normalized };
    }
  }, [activeDocId, activeDoc?.berita_acara, activeDoc?.signature]);

  if (!activeDoc || !activeDocId) {
    return (
      <div className="panel-card" style={{ padding: 36, textAlign: "center", alignItems: "center", gap: 12 }}>
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <rect x="4" y="3" width="16" height="18" rx="3" stroke="#0d9488" strokeWidth="2" />
          <path d="M8 8h8M8 12h8M8 16h5" stroke="#0d9488" strokeWidth="2" strokeLinecap="round" />
        </svg>
        <h2 style={{ margin: 0, fontSize: 20 }}>Belum Ada Dokumen Aktif</h2>
        <p style={{ margin: 0, color: "var(--muted)", fontSize: 14 }}>
          Scan surat Form 4T di Menu <strong>1. Scan</strong> terlebih dahulu.
        </p>
        <button type="button" className="btn btn-primary" onClick={onSwitchScanTab}>
          <ScanLine size={17} />
          <span>Ke Menu 1. Scan</span>
        </button>
      </div>
    );
  }

  const updateField = (field, val) => {
    setDraft((prev) => ({ ...prev, [field]: val }));
    setDirty(true);
  };

  const updateSigSlot = (slotKey, patch) => {
    setDraft((prev) => ({
      ...prev,
      signatures: {
        ...prev.signatures,
        [slotKey]: {
          ...prev.signatures[slotKey],
          ...patch,
        },
      },
    }));
    setDirty(true);
  };

  const persistDraft = async (silent = false) => {
    if (!activeDocId) return true;
    setSaving(true);
    try {
      const res = await fetch(`/api/documents/${activeDocId}/berita-acara`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(draft),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal menyimpan data Berita Acara.");
      if (data.document) {
        onDocUpdated(data.document);
      }
      setDirty(false);
      if (!silent) onToast("Berita Acara & TTD tersimpan.", "success");
      return true;
    } catch (err) {
      onToast(err.message || "Gagal menyimpan Berita Acara.", "warning");
      return false;
    } finally {
      setSaving(false);
    }
  };

  const handleExportAfterSave = async (kind) => {
    if (dirty) {
      const ok = await persistDraft(true);
      if (!ok) return;
    }
    onExportAttempt(kind);
  };

  const handleFillToday = () => {
    const now = new Date();
    const hariStr = new Intl.DateTimeFormat("id-ID", { weekday: "long" }).format(now);
    const tglStr = new Intl.DateTimeFormat("id-ID", {
      day: "2-digit",
      month: "long",
      year: "numeric",
    }).format(now);
    setDraft((prev) => ({
      ...prev,
      hari: hariStr,
      tanggal_ttd: tglStr,
    }));
    setDirty(true);
  };

  const handleRestoreInitialPhoto = () => {
    if (!initialExtractedRef.current?.data) return;
    setDraft(initialExtractedRef.current.data);
    setDirty(true);
    onToast("Dikembalikan ke hasil bacaan foto awal.", "info");
  };

  const handleUploadSigFile = (slotKey, file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        updateSigSlot(slotKey, { image_data: reader.result });
      }
    };
    reader.readAsDataURL(file);
  };

  const filledMetaCount = ["nomor_tpp", "nama_wh", "tgl_retur", "telepon", "jam_cetak"].filter(
    (k) => String(draft[k] || "").trim().length > 0
  ).length;
  const sigCount = SLOT_ORDER.filter((s) => Boolean(draft.signatures?.[s.key]?.image_data)).length;
  const padSlotMeta = SLOT_ORDER.find((s) => s.key === padSlotKey);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {/* BARIS ATAS RINGKAS (LOGO SVG + AKSI CETAK/SIMPAN) */}
      <div className="panel-card">
        <div className="panel-head" style={{ padding: "8px 14px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <div
              style={{
                width: 34,
                height: 34,
                borderRadius: 9,
                background: "#e6f5f2",
                border: "1px solid #a7f3d0",
                display: "grid",
                placeItems: "center",
                flexShrink: 0,
              }}
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="4" y="3" width="16" height="18" rx="2.5" stroke="#0f766e" strokeWidth="2.1" />
                <path d="M8 8h8M8 12h8M8 16h5" stroke="#0f766e" strokeWidth="2.1" strokeLinecap="round" />
              </svg>
            </div>
            <strong style={{ fontSize: 16 }}>Berita Acara Form 4T</strong>
            <span className={`badge ${dirty ? "badge-amber" : "badge-emerald"}`}>
              {dirty ? "Belum Disimpan" : `${filledMetaCount}/5 Info • ${sigCount}/3 TTD`}
            </span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
            {initialExtractedRef.current?.docId === activeDocId && (
              <button
                type="button"
                className="btn"
                style={{ minHeight: 36, padding: "0 10px" }}
                onClick={handleRestoreInitialPhoto}
                title="Kembalikan ke hasil bacaan foto awal"
                aria-label="Reset ke hasil foto awal"
              >
                <RotateCcw size={16} />
              </button>
            )}
            <button type="button" className="btn btn-primary" style={{ minHeight: 36 }} disabled={saving} onClick={() => persistDraft(false)}>
              <Save size={16} />
              <span>{saving ? "Menyimpan..." : "Simpan"}</span>
            </button>
            <button type="button" className={`btn ${SLOT_ORDER.every((s) => Boolean(draft.signatures?.[s.key]?.image_data?.startsWith("data:image/"))) ? "btn-emerald btn-sheen" : ""}`} style={{ minHeight: 36 }} disabled={saving} onClick={() => handleExportAfterSave("print")}>
              <Printer size={16} />
              <span>Cetak PDF</span>
            </button>
            <button type="button" className="btn btn-emerald" style={{ minHeight: 36 }} disabled={saving} onClick={() => handleExportAfterSave("excel")}>
              <FileSpreadsheet size={16} />
              <span>Excel</span>
            </button>
          </div>
        </div>
      </div>

      {/* BARIS TENGAH KIRI-KANAN: 1. IDENTITAS NOTA (KIRI) & 2. TEMPAT TANGGAL (KANAN) */}
      <div className="ba-top-split stagger-row" style={{ animationDelay: "40ms" }}>
        {/* KIRI: 1. IDENTITAS NOTA */}
        <div className="panel-card stagger-row" style={{ padding: "12px 14px", gap: 8, animationDelay: "120ms" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span
              style={{
                width: 24,
                height: 24,
                borderRadius: 7,
                background: "#e6f5f2",
                display: "grid",
                placeItems: "center",
                color: "#0f766e",
                fontWeight: 800,
                fontSize: 12,
              }}
            >
              1
            </span>
            <strong style={{ fontSize: 14.5 }}>Identitas Nota</strong>
          </div>

          <div className="ba-meta-grid-3">
            <div>
              <label className="field-label" htmlFor="ba-nomor-tpp">Nomor TPP</label>
              <input
                id="ba-nomor-tpp"
                type="text"
                className="field-input mono"
                placeholder="No. TPP"
                value={draft.nomor_tpp}
                onChange={(e) => updateField("nomor_tpp", e.target.value)}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="ba-nama-wh">Nama WH</label>
              <input
                id="ba-nama-wh"
                type="text"
                className="field-input"
                placeholder="Nama Gudang"
                value={draft.nama_wh}
                onChange={(e) => updateField("nama_wh", e.target.value)}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="ba-tgl-retur">Tanggal Retur</label>
              <input
                id="ba-tgl-retur"
                type="text"
                className="field-input mono"
                placeholder="dd/mm/yyyy"
                value={draft.tgl_retur}
                onChange={(e) => updateField("tgl_retur", e.target.value)}
              />
            </div>
          </div>

          <div className="ba-meta-grid-2">
            <div>
              <label className="field-label" htmlFor="ba-telepon">Telepon</label>
              <input
                id="ba-telepon"
                type="text"
                className="field-input mono"
                placeholder="No. Telepon"
                value={draft.telepon}
                onChange={(e) => updateField("telepon", e.target.value)}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="ba-jam-cetak">Jam Cetak</label>
              <input
                id="ba-jam-cetak"
                type="text"
                className="field-input mono"
                placeholder="00:00:00"
                value={draft.jam_cetak}
                onChange={(e) => updateField("jam_cetak", e.target.value)}
              />
            </div>
          </div>
        </div>

        {/* KANAN: 2. TEMPAT, HARI & TANGGAL */}
        <div className="panel-card stagger-row" style={{ padding: "12px 14px", gap: 8, animationDelay: "120ms" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span
                style={{
                  width: 24,
                  height: 24,
                  borderRadius: 7,
                  background: "#ecfdf5",
                  display: "grid",
                  placeItems: "center",
                  color: "#047857",
                  fontWeight: 800,
                  fontSize: 12,
                }}
              >
                2
              </span>
              <strong style={{ fontSize: 14.5 }}>Tempat &amp; Tanggal</strong>
            </div>
            <button
              type="button"
              className="btn"
              style={{ minHeight: 30, padding: "2px 10px", fontSize: 12.5 }}
              onClick={handleFillToday}
              title="Isi Hari dan Tanggal hari ini secara otomatis"
            >
              <Calendar size={14} />
              <span>Hari Ini</span>
            </button>
          </div>

          <div>
            <label className="field-label" htmlFor="ba-tempat">Tempat / Kota</label>
            <input
              id="ba-tempat"
              type="text"
              className="field-input"
              placeholder="Contoh: Cikarang"
              value={draft.tempat}
              onChange={(e) => updateField("tempat", e.target.value)}
            />
          </div>

          <div className="ba-meta-grid-2">
            <div>
              <label className="field-label" htmlFor="ba-hari">Hari</label>
              <input
                id="ba-hari"
                type="text"
                className="field-input"
                placeholder="Contoh: Kamis"
                value={draft.hari}
                onChange={(e) => updateField("hari", e.target.value)}
              />
            </div>
            <div>
              <label className="field-label" htmlFor="ba-tanggal-ttd">Tanggal</label>
              <input
                id="ba-tanggal-ttd"
                type="text"
                className="field-input"
                placeholder="27 Nov 2026"
                value={draft.tanggal_ttd}
                onChange={(e) => updateField("tanggal_ttd", e.target.value)}
              />
            </div>
          </div>
        </div>
      </div>

      {/* BARIS BAWAH: 3. TANDA TANGAN (DIBUAT, DISETUJUI, DITERIMA) */}
      <div className="panel-card stagger-row" style={{ padding: "12px 14px", gap: 8, animationDelay: "120ms" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span
            style={{
              width: 24,
              height: 24,
              borderRadius: 7,
              background: "#fff7ed",
              display: "grid",
              placeItems: "center",
              color: "#b45309",
              fontWeight: 800,
              fontSize: 12,
            }}
          >
            3
          </span>
          <strong style={{ fontSize: 14.5 }}>Tanda Tangan (Dibuat, Disetujui, Diterima)</strong>
        </div>

        <div className="ba-sig-grid">
          {SLOT_ORDER.map((item) => {
            const slot = draft.signatures[item.key] || { label: item.label, role: item.defaultRole, name: "", image_data: "" };
            const hasImg = Boolean(slot.image_data && slot.image_data.startsWith("data:image/"));
            return (
              <div
                key={item.key}
                className={`ba-sig-card ${hasImg ? "is-signed" : ""}`}
                style={{
                  border: "1px solid var(--line)",
                  borderRadius: 10,
                  background: "var(--surface-alt)",
                  padding: 10,
                  display: "flex",
                  flexDirection: "column",
                  gap: 7,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong style={{ fontSize: 13.5 }}>{slot.label || item.label}</strong>
                  <span className={`badge ${hasImg ? "badge-emerald is-signed-pop" : "badge-slate"}`}>
                    {hasImg ? "Ada TTD" : "Kosong"}
                  </span>
                </div>

                {/* Preview Box Ramping (Pas 1 Layar) */}
                <div
                  className={!hasImg ? "ba-sig-empty-box" : ""}
                  style={{
                    height: 68,
                    borderRadius: 8,
                    border: "1px dashed var(--line)",
                    background: "#ffffff",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: 4,
                    overflow: "hidden",
                  }}
                >
                  {hasImg ? (
                    <img
                      src={slot.image_data}
                      alt={`TTD ${item.label}`}
                      style={{ maxHeight: 58, maxWidth: "100%", objectFit: "contain" }}
                    />
                  ) : (
                    <span style={{ fontSize: 12, color: "var(--muted)" }}>Belum ada TTD</span>
                  )}
                </div>

                {/* Tombol Aksi SVG Ramah Orang Tua */}
                <div style={{ display: "flex", gap: 6 }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    style={{ flex: 1, minHeight: 34, fontSize: 12.5, padding: "2px 8px" }}
                    onClick={() => setPadSlotKey(item.key)}
                  >
                    <PenTool size={14} />
                    <span>Gambar TTD</span>
                  </button>
                  <input
                    ref={(el) => {
                      uploadInputRefs.current[item.key] = el;
                    }}
                    type="file"
                    accept="image/*"
                    style={{ display: "none" }}
                    onChange={(e) => {
                      handleUploadSigFile(item.key, e.target.files?.[0]);
                      e.target.value = "";
                    }}
                  />
                  <button
                    type="button"
                    className="btn"
                    style={{ minHeight: 34, padding: "2px 9px" }}
                    onClick={() => uploadInputRefs.current[item.key]?.click()}
                    title="Unggah gambar tanda tangan"
                    aria-label={`Unggah TTD ${item.label}`}
                  >
                    <Upload size={14} />
                  </button>
                  {hasImg && (
                    <button
                      type="button"
                      className="btn"
                      style={{ minHeight: 34, padding: "2px 9px", color: "var(--danger)" }}
                      onClick={() => updateSigSlot(item.key, { image_data: "" })}
                      title="Hapus gambar tanda tangan"
                      aria-label={`Hapus TTD ${item.label}`}
                    >
                      <Trash2 size={14} />
                    </button>
                  )}
                </div>

                <div className="ba-sig-inputs">
                  <div>
                    <label className="field-label" htmlFor={`sig-name-${item.key}`}>Nama</label>
                    <input
                      id={`sig-name-${item.key}`}
                      type="text"
                      className="field-input"
                      placeholder="Nama..."
                      value={slot.name}
                      onChange={(e) => updateSigSlot(item.key, { name: e.target.value })}
                    />
                  </div>
                  <div>
                    <label className="field-label" htmlFor={`sig-role-${item.key}`}>Jabatan</label>
                    <input
                      id={`sig-role-${item.key}`}
                      type="text"
                      className="field-input"
                      placeholder={item.defaultRole}
                      value={slot.role}
                      onChange={(e) => updateSigSlot(item.key, { role: e.target.value })}
                    />
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <SignaturePadModal
        open={Boolean(padSlotKey)}
        slotTitle={padSlotMeta?.label || ""}
        onClose={() => setPadSlotKey(null)}
        onSave={(dataUrl) => {
          if (padSlotKey) updateSigSlot(padSlotKey, { image_data: dataUrl });
          setPadSlotKey(null);
        }}
      />
    </div>
  );
}
