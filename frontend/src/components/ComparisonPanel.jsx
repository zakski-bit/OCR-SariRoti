import React, { useEffect, useState } from "react";
import { RefreshCw, Check, AlertTriangle, Plus, Trash2, Save } from "lucide-react";

/**
 * Tab 3: Audit Form 4T vs Conveyor Computer Vision Comparison.
 * Designed for older operators: clear large figures, plain labels, minimal clutter.
 */
export default function ComparisonPanel({ activeDocId, onToast }) {
  const [comp, setComp] = useState(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [editItems, setEditItems] = useState([]);

  const loadComparison = async () => {
    if (!activeDocId) return;
    setLoading(true);
    try {
      const res = await fetch(`/api/comparison/${activeDocId}`);
      if (!res.ok) return;
      const data = await res.json();
      setComp(data);

      // Initialize editable Conveyor CV rows using detected models
      const models = data.models || [];
      setEditItems(
        models.map((m) => ({
          model_name: m.model_name,
          cv_qty: data.has_cv_data ? String(m.cv_qty) : "",
        }))
      );
    } catch {
      onToast("Gagal memuat data komparasi.", "warning");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadComparison();
  }, [activeDocId]);

  const handleSaveConveyor = async (e) => {
    e.preventDefault();
    if (!activeDocId) return;
    setSaving(true);
    try {
      const items = editItems
        .filter((it) => String(it.model_name || "").trim() !== "")
        .map((it) => ({
          model_name: String(it.model_name).trim().toUpperCase(),
          cv_qty: Math.max(0, parseInt(it.cv_qty, 10) || 0),
        }));

      const res = await fetch("/api/comparison/conveyor", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          doc_id: activeDocId,
          source_name: "Kamera Conveyor",
          items,
        }),
      });
      if (!res.ok) throw new Error("Gagal menyimpan data conveyor");
      onToast("Data Conveyor tersimpan dan dibandingkan.", "success");
      await loadComparison();
    } catch (err) {
      onToast(err.message, "warning");
    } finally {
      setSaving(false);
    }
  };

  const fillSameAsAudit = () => {
    if (!comp?.models) return;
    setEditItems(
      comp.models.map((m) => ({
        model_name: m.model_name,
        cv_qty: String(m.audit_qty),
      }))
    );
  };

  const addModelRow = () => {
    setEditItems((prev) => [...prev, { model_name: "", cv_qty: "0" }]);
  };

  const removeModelRow = (idx) => {
    setEditItems((prev) => prev.filter((_, i) => i !== idx));
  };

  const auditTotal = comp?.audit_total_qty || 0;
  const cvTotal = comp?.has_cv_data ? comp.cv_total_qty : null;
  const diffTotal = comp?.has_cv_data ? comp.diff_total : null;
  const isMatch = comp?.status === "COCOK";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Top 3 Large Summary Cards */}
      <div className="compare-summary-grid">
        <div className="panel-card" style={{ padding: 16 }}>
          <span className="field-label">Total Kertas Form 4T</span>
          <strong className="mono" style={{ fontSize: 28 }}>
            {Number(auditTotal).toLocaleString("id-ID")} pcs
          </strong>
        </div>

        <div className="panel-card" style={{ padding: 16 }}>
          <span className="field-label">Total Kamera Conveyor</span>
          <strong className="mono" style={{ fontSize: 28 }}>
            {cvTotal !== null ? `${Number(cvTotal).toLocaleString("id-ID")} pcs` : "Belum ada data"}
          </strong>
        </div>

        <div className="panel-card" style={{ padding: 16 }}>
          <span className="field-label">Status Komparasi</span>
          {cvTotal === null ? (
            <strong style={{ fontSize: 20, color: "var(--muted)" }}>Menunggu Data Conveyor</strong>
          ) : isMatch ? (
            <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--emerald-ink)" }}>
              <Check size={24} />
              <strong style={{ fontSize: 22 }}>COCOK (Selisih 0)</strong>
            </div>
          ) : (
            <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--amber-ink)" }}>
              <AlertTriangle size={24} />
              <strong className="mono" style={{ fontSize: 22 }}>
                SELISIH {diffTotal > 0 ? `+${diffTotal.toLocaleString("id-ID")}` : diffTotal.toLocaleString("id-ID")} pcs
              </strong>
            </div>
          )}
        </div>
      </div>

      {/* Main Split: Model Comparison Table + Conveyor Data Input */}
      <div className="compare-body-grid">
        <div className="panel-card">
          <div className="panel-head">
            <strong style={{ fontSize: 15 }}>Perbandingan Per Model Roti</strong>
            <button type="button" className="btn" onClick={loadComparison} disabled={loading}>
              <RefreshCw size={15} />
              <span>Segarkan</span>
            </button>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="audit-table">
              <thead>
                <tr>
                  <th>Model Roti</th>
                  <th style={{ textAlign: "right" }}>Kertas 4T</th>
                  <th style={{ textAlign: "right" }}>Conveyor CV</th>
                  <th style={{ textAlign: "right" }}>Selisih</th>
                  <th style={{ textAlign: "center" }}>Status</th>
                </tr>
              </thead>
              <tbody>
                {(comp?.models || []).length === 0 ? (
                  <tr>
                    <td colSpan={5} style={{ textAlign: "center", padding: 24, color: "var(--muted)" }}>
                      Belum ada data model roti.
                    </td>
                  </tr>
                ) : (
                  (comp?.models || []).map((m) => (
                    <tr key={m.model_name}>
                      <td style={{ fontWeight: 800, fontSize: 14 }}>{m.model_name}</td>
                      <td className="mono" style={{ textAlign: "right", fontSize: 15, fontWeight: 700 }}>
                        {Number(m.audit_qty).toLocaleString("id-ID")}
                      </td>
                      <td className="mono" style={{ textAlign: "right", fontSize: 15, fontWeight: 700 }}>
                        {comp?.has_cv_data ? Number(m.cv_qty).toLocaleString("id-ID") : "—"}
                      </td>
                      <td className="mono" style={{ textAlign: "right", fontSize: 15, fontWeight: 800 }}>
                        {comp?.has_cv_data
                          ? m.diff > 0
                            ? `+${m.diff.toLocaleString("id-ID")}`
                            : m.diff.toLocaleString("id-ID")
                          : "—"}
                      </td>
                      <td style={{ textAlign: "center" }}>
                        {m.status === "COCOK" ? (
                          <span className="badge badge-emerald">COCOK</span>
                        ) : m.status === "SELISIH" ? (
                          <span className="badge badge-amber">SELISIH</span>
                        ) : (
                          <span className="badge badge-neutral">MENUNGGU</span>
                        )}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Conveyor Input / Simulation Panel */}
        <form className="panel-card" onSubmit={handleSaveConveyor}>
          <div className="panel-head">
            <strong style={{ fontSize: 15 }}>Data Hitungan Mesin Conveyor</strong>
            <button type="button" className="btn" onClick={fillSameAsAudit}>
              <span>Isi Sesuai 4T</span>
            </button>
          </div>

          <div style={{ padding: 14, display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 340, overflowY: "auto" }}>
              {editItems.map((it, idx) => (
                <div key={idx} style={{ display: "grid", gridTemplateColumns: "1fr 120px 40px", gap: 8, alignItems: "center" }}>
                  <input
                    className="field-input"
                    placeholder="Nama Model"
                    value={it.model_name}
                    onChange={(e) =>
                      setEditItems((prev) =>
                        prev.map((row, i) => (i === idx ? { ...row, model_name: e.target.value } : row))
                      )
                    }
                  />
                  <input
                    type="number"
                    min="0"
                    className="field-input mono"
                    style={{ textAlign: "right", fontWeight: 800 }}
                    placeholder="0"
                    value={it.cv_qty}
                    onChange={(e) =>
                      setEditItems((prev) =>
                        prev.map((row, i) => (i === idx ? { ...row, cv_qty: e.target.value } : row))
                      )
                    }
                  />
                  <button
                    type="button"
                    className="btn btn-danger-outline"
                    style={{ minHeight: 38, padding: 0 }}
                    onClick={() => removeModelRow(idx)}
                    aria-label="Hapus baris model"
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              ))}
            </div>

            <div style={{ display: "flex", gap: 10, marginTop: 6 }}>
              <button type="button" className="btn" onClick={addModelRow}>
                <Plus size={16} />
                <span>Tambah Model</span>
              </button>
              <button type="submit" className="btn btn-primary" style={{ flex: 1 }} disabled={saving}>
                <Save size={16} />
                <span>{saving ? "Menyimpan..." : "Bandingkan Sekarang"}</span>
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
