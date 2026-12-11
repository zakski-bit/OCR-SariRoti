import React, { useEffect, useState } from "react";
import {
  Printer,
  FileSpreadsheet,
  FolderOpen,
  Trash2,
  X,
  Plus,
  BookOpen,
} from "lucide-react";

/**
 * Structured Settings Modal (Elder-friendly):
 * - Top Print / Export bar: Cetak PDF or Unduh Excel for active scan.
 * - Section 1: Database (Reprint PDF, Export Excel, or Delete saved records).
 * - Section 2: Self-Learning + Accuracy Measurement (clean, zero dev clutter).
 */
export default function SettingsModal({
  open,
  onClose,
  activeDocId,
  activeDocName,
  onExportAttempt,
  onToast,
}) {
  const [section, setSection] = useState("database"); // database | katalog
  const [verifiedList, setVerifiedList] = useState([]);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [catalogList, setCatalogList] = useState([]);
  const [skuForm, setSkuForm] = useState({ plu: "", name: "", unit: "BAG", standard_conv: "1 * 1" });
  const [skuSearch, setSkuSearch] = useState("");

  const loadData = async () => {
    try {
      const [vrRes, catRes] = await Promise.all([
        fetch("/api/verified-returs?limit=30"),
        fetch("/api/catalog"),
      ]);
      if (vrRes.ok) setVerifiedList((await vrRes.json()).records || []);
      if (catRes.ok) setCatalogList((await catRes.json()).catalog || []);
    } catch {
      onToast("Gagal memuat pengaturan.", "warning");
    }
  };

  useEffect(() => {
    if (open) {
      setConfirmDeleteId(null);
      loadData();
    }
  }, [open, activeDocId]);

  if (!open) return null;

  const deleteArchive = async (docId) => {
    const res = await fetch(`/api/verified-returs/${docId}`, { method: "DELETE" });
    if (res.ok) {
      onToast("Data dihapus dari folder penyimpanan.", "info");
      setConfirmDeleteId(null);
      loadData();
    } else {
      onToast("Gagal menghapus data.", "warning");
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="settings-modal" onClick={(e) => e.stopPropagation()}>
        {/* Header */}
        <div className="settings-head">
          <strong style={{ fontSize: 18 }}>Pengaturan &amp; Cetak Laporan</strong>
          <button type="button" className="btn" onClick={onClose} aria-label="Tutup Pengaturan">
            <X size={18} />
            <span>Tutup</span>
          </button>
        </div>

        {/* Print / Export Current Active Document */}
        <div className="settings-export-bar">
          <div>
            <div style={{ fontSize: 12, fontWeight: 700, color: "var(--muted)", textTransform: "uppercase" }}>
              Cetak Kertas Aktif
            </div>
            <strong style={{ fontSize: 15 }}>{activeDocName || "Dokumen Aktif"}</strong>
          </div>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-emerald"
              style={{ minHeight: 44, padding: "8px 18px", fontSize: 14 }}
              onClick={() => onExportAttempt("print")}
            >
              <Printer size={17} />
              <span>Cetak PDF</span>
            </button>
            <button
              type="button"
              className="btn btn-primary"
              style={{ minHeight: 44, padding: "8px 18px", fontSize: 14 }}
              onClick={() => onExportAttempt("excel")}
            >
              <FileSpreadsheet size={17} />
              <span>Unduh Excel</span>
            </button>
          </div>
        </div>

        {/* Clean Setting Tabs: Database, Katalog SKU & Self-Learning */}
        <div className="settings-tabs">
          <button
            type="button"
            className={`nav-tab ${section === "database" ? "is-active" : ""}`}
            onClick={() => setSection("database")}
          >
            <FolderOpen size={16} />
            <span>Folder Penyimpanan</span>
          </button>
          <button
            type="button"
            className={`nav-tab ${section === "katalog" ? "is-active" : ""}`}
            onClick={() => setSection("katalog")}
          >
            <BookOpen size={16} />
            <span>Katalog SKU</span>
          </button>
        </div>

        {/* Scrollable Setting Body */}
        <div className="settings-body">
          {section === "database" && (
            <div className="panel-card">
              <div className="panel-head">
                <strong style={{ fontSize: 15 }}>Riwayat di Folder Penyimpanan</strong>
                <span className="badge badge-neutral">{verifiedList.length} Dokumen</span>
              </div>

              <div style={{ overflowX: "auto" }}>
                <table className="audit-table">
                  <thead>
                    <tr>
                      <th>Dokumen</th>
                      <th style={{ textAlign: "right" }}>Baris</th>
                      <th style={{ textAlign: "right" }}>Total Qty</th>
                      <th style={{ textAlign: "center" }}>Status</th>
                      <th>Tanggal</th>
                      <th style={{ textAlign: "right" }}>Pilihan</th>
                    </tr>
                  </thead>
                  <tbody>
                    {verifiedList.length === 0 ? (
                      <tr>
                        <td colSpan={6} style={{ textAlign: "center", padding: 28, color: "var(--muted)" }}>
                          Belum ada data tersimpan. Selesaikan scan lalu klik tombol <strong>SIMPAN</strong> di kanan atas.
                        </td>
                      </tr>
                    ) : (
                      verifiedList.map((v) => (
                        <tr key={v.doc_id}>
                          <td style={{ fontWeight: 700, fontSize: 14 }}>{v.doc_name}</td>
                          <td className="mono" style={{ textAlign: "right" }}>
                            {Number(v.total_rows || 0).toLocaleString("id-ID")}
                          </td>
                          <td className="mono" style={{ textAlign: "right", fontWeight: 800 }}>
                            {Number(v.total_qty || 0).toLocaleString("id-ID")} pcs
                          </td>
                          <td style={{ textAlign: "center" }}>
                            <span className={`badge ${v.audit_status === "VERIFIED" ? "badge-emerald" : "badge-amber"}`}>
                              {v.audit_status === "VERIFIED" ? "LENGKAP" : "PARSIAL"}
                            </span>
                          </td>
                          <td className="mono" style={{ fontSize: 12, color: "var(--muted)" }}>
                            {v.verified_at}
                          </td>
                          <td style={{ textAlign: "right" }}>
                            <div style={{ display: "inline-flex", gap: 6, flexWrap: "wrap", justifyContent: "flex-end" }}>
                              <button
                                type="button"
                                className="btn"
                                style={{ minHeight: 34, padding: "4px 10px" }}
                                onClick={() => window.open(`/api/verified-returs/${v.doc_id}/berita-acara`, "_blank")}
                              >
                                <Printer size={14} />
                                <span>PDF</span>
                              </button>
                              <button
                                type="button"
                                className="btn"
                                style={{ minHeight: 34, padding: "4px 10px" }}
                                onClick={() => {
                                  window.location.href = `/api/verified-returs/${v.doc_id}/export/excel`;
                                }}
                              >
                                <FileSpreadsheet size={14} />
                                <span>Excel</span>
                              </button>
                              {confirmDeleteId === v.doc_id ? (
                                <button
                                  type="button"
                                  className="btn"
                                  style={{
                                    minHeight: 34,
                                    padding: "4px 10px",
                                    background: "var(--danger)",
                                    borderColor: "var(--danger)",
                                    color: "#fff",
                                  }}
                                  onClick={() => deleteArchive(v.doc_id)}
                                >
                                  Yakin Hapus?
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  className="btn btn-danger-outline"
                                  style={{ minHeight: 34, padding: "4px 10px" }}
                                  onClick={() => setConfirmDeleteId(v.doc_id)}
                                  aria-label={`Hapus ${v.doc_name}`}
                                >
                                  <Trash2 size={14} />
                                  <span>Hapus</span>
                                </button>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {section === "katalog" && (
            <div style={{ display: "grid", gap: 12 }}>
              <form className="panel-card" style={{ padding: 14, display: "grid", gap: 10 }} onSubmit={handleAddSku}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <strong style={{ fontSize: 15 }}>Tambah SKU Baru (Tanpa Rebuild APK)</strong>
                  <span className="badge badge-neutral">{catalogList.length} SKU</span>
                </div>
                <div className="field-grid" style={{ gap: 8 }}>
                  <div>
                    <label className="field-label">PLU *</label>
                    <input
                      className="field-input mono"
                      placeholder="100999"
                      value={skuForm.plu}
                      onChange={(e) => setSkuForm((f) => ({ ...f, plu: e.target.value }))}
                    />
                  </div>
                  <div style={{ gridColumn: "span 2" }}>
                    <label className="field-label">Nama Produk *</label>
                    <input
                      className="field-input"
                      placeholder="SARI ROTI BARU COKLAT 55G"
                      value={skuForm.name}
                      onChange={(e) => setSkuForm((f) => ({ ...f, name: e.target.value }))}
                    />
                  </div>
                  <div>
                    <label className="field-label">Satuan</label>
                    <input
                      className="field-input"
                      value={skuForm.unit}
                      onChange={(e) => setSkuForm((f) => ({ ...f, unit: e.target.value }))}
                    />
                  </div>
                </div>
                <div style={{ display: "flex", justifyContent: "flex-end" }}>
                  <button type="submit" className="btn btn-emerald">
                    <Plus size={16} />
                    <span>Tambah SKU Baru</span>
                  </button>
                </div>
              </form>

              <div className="panel-card" style={{ padding: 14 }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, marginBottom: 10 }}>
                  <strong style={{ fontSize: 15 }}>Daftar Master Katalog SQLite</strong>
                  <input
                    className="field-input"
                    style={{ maxWidth: 220, minHeight: 34, padding: "4px 10px" }}
                    placeholder="Cari PLU / nama..."
                    value={skuSearch}
                    onChange={(e) => setSkuSearch(e.target.value)}
                  />
                </div>
                <div style={{ maxHeight: 240, overflowY: "auto" }}>
                  <table className="audit-table">
                    <thead>
                      <tr>
                        <th>PLU</th>
                        <th>Nama Produk</th>
                        <th>Satuan</th>
                        <th>Konversi</th>
                      </tr>
                    </thead>
                    <tbody>
                      {catalogList
                        .filter((it) => {
                          const q = skuSearch.trim().toUpperCase();
                          return !q || String(it.plu).includes(q) || String(it.name).toUpperCase().includes(q);
                        })
                        .map((it) => (
                          <tr key={it.plu}>
                            <td className="mono">{it.plu}</td>
                            <td style={{ fontWeight: 600 }}>{it.name}</td>
                            <td>{it.unit}</td>
                            <td className="mono">{it.standard_conv}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
