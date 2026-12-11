import React, { useEffect, useRef, useState } from "react";
import { Check, AlertTriangle, Search, X } from "lucide-react";
import { useCountUp } from "../utils/useCountUp";

/**
 * Right-pane compact scrollable Audit Table with live search-to-photo highlight.
 * Typing a product name, PLU, or bread model automatically selects the matching row
 * so ScanViewer points to its exact line on the paper photo.
 */
export default function AuditTable({
  rows,
  totalQty = 0,
  selectedRowId,
  lastSavedRowId = null,
  filterMode,
  onFilterChange,
  onSelectRow,
}) {
  const rowRefs = useRef({});
  const [searchQuery, setSearchQuery] = useState("");
  const [popTotal, setPopTotal] = useState(false);
  const animatedTotal = useCountUp(totalQty, 440);
  const prevTotalRef = useRef(totalQty);
  const reviewCount = rows.filter((r) => String(r.status || "").includes("QUARANTINE") || r.qty === null).length;
  const okCount = Math.max(0, rows.length - reviewCount);
  const progressPct = rows.length > 0 ? Math.round((okCount / rows.length) * 100) : 0;

  useEffect(() => {
    if (prevTotalRef.current !== totalQty) {
      prevTotalRef.current = totalQty;
      setPopTotal(true);
      const t = setTimeout(() => setPopTotal(false), 500);
      return () => clearTimeout(t);
    }
    return undefined;
  }, [totalQty]);

  useEffect(() => {
    const el = selectedRowId != null ? rowRefs.current[selectedRowId] : null;
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [selectedRowId]);

  const baseRows =
    filterMode === "QUARANTINE"
      ? rows.filter((r) => String(r.status || "").includes("QUARANTINE") || r.qty === null)
      : rows;

  const q = searchQuery.trim().toUpperCase();
  const visibleRows = q
    ? rows.filter((r) => {
        const hay = `${r.plu || ""} ${r.name || ""} ${r.model_name || ""} ${r.row_id || r.id || ""}`.toUpperCase();
        return hay.includes(q);
      })
    : baseRows;

  const handleSearchChange = (val) => {
    setSearchQuery(val);
    const term = val.trim().toUpperCase();
    if (!term) return;
    const firstMatch = rows.find((r) => {
      const hay = `${r.plu || ""} ${r.name || ""} ${r.model_name || ""} ${r.row_id || r.id || ""}`.toUpperCase();
      return hay.includes(term);
    });
    if (firstMatch) {
      onSelectRow(firstMatch.row_id || firstMatch.id);
    }
  };

  return (
    <>
      <div className="panel-head" style={{ gap: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <button
            type="button"
            className={`btn ${filterMode === "QUARANTINE" && !q ? "btn-primary" : ""}`}
            style={{ minHeight: 36, padding: "4px 12px", fontSize: 13 }}
            onClick={() => {
              setSearchQuery("");
              onFilterChange("QUARANTINE");
            }}
          >
            Perlu Cek ({reviewCount.toLocaleString("id-ID")})
          </button>
          <button
            type="button"
            className={`btn ${filterMode === "ALL" && !q ? "btn-primary" : ""}`}
            style={{ minHeight: 36, padding: "4px 12px", fontSize: 13 }}
            onClick={() => {
              setSearchQuery("");
              onFilterChange("ALL");
            }}
          >
            Semua ({rows.length.toLocaleString("id-ID")})
          </button>
        </div>

        {/* Live Search: typing PLU / Nama / Model Roti jumps straight to photo row */}
        <div style={{ position: "relative", flex: "1 1 170px", maxWidth: 260 }}>
          <Search
            size={15}
            style={{ position: "absolute", left: 10, top: "50%", transform: "translateY(-50%)", color: "var(--muted)", pointerEvents: "none" }}
          />
          <input
            type="text"
            className="field-input"
            style={{ minHeight: 36, paddingLeft: 32, paddingRight: q ? 28 : 10, fontSize: 13 }}
            placeholder="Cari roti / model..."
            value={searchQuery}
            onChange={(e) => handleSearchChange(e.target.value)}
            aria-label="Cari baris roti atau model"
          />
          {q && (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              style={{
                position: "absolute",
                right: 6,
                top: "50%",
                transform: "translateY(-50%)",
                border: 0,
                background: "transparent",
                color: "var(--muted)",
                cursor: "pointer",
                display: "flex",
                padding: 2,
              }}
              aria-label="Hapus pencarian"
            >
              <X size={14} />
            </button>
          )}
        </div>

        <span className={`mono badge badge-neutral ${popTotal ? "is-total-pop" : ""}`} style={{ fontSize: 13, fontWeight: 800, padding: "5px 10px" }}>
          Total: {animatedTotal.toLocaleString("id-ID")} pcs
        </span>
      </div>

      {rows.length > 0 && (
        <div
          className="audit-progress-bar"
          title={`${okCount} dari ${rows.length} baris sudah OK (${progressPct}%)`}
          aria-label={`Progres audit ${okCount} dari ${rows.length} baris OK`}
        >
          <div className="audit-progress-fill" style={{ width: `${progressPct}%` }} />
        </div>
      )}

      <div className="table-scroll">
        <table className="audit-table">
          <thead>
            <tr>
              <th style={{ width: 42, textAlign: "center" }}>#</th>
              <th style={{ width: 80 }}>PLU</th>
              <th>Nama Roti</th>
              <th style={{ width: 78, textAlign: "right" }}>Qty</th>
              <th style={{ width: 88, textAlign: "center" }}>Status</th>
            </tr>
          </thead>
          <tbody>
            {visibleRows.length === 0 ? (
              <tr>
                <td colSpan={5} style={{ textAlign: "center", padding: 28, color: "var(--muted)", fontSize: 14, fontWeight: 600 }}>
                  {q
                    ? `Tidak ada baris cocok dengan "${searchQuery}".`
                    : filterMode === "QUARANTINE"
                    ? "Semua baris sudah OK."
                    : "Belum ada data."}
                </td>
              </tr>
            ) : (
              visibleRows.map((r) => {
                const rid = r.row_id || r.id;
                const isQuar = String(r.status || "").includes("QUARANTINE") || r.qty === null;
                const isSel = rid === selectedRowId;
                const isJustSaved = rid === lastSavedRowId;

                return (
                  <tr key={rid} ref={(el) => { if (el) rowRefs.current[rid] = el; }} className={`${isSel ? "is-selected" : ""} ${isJustSaved ? "is-just-saved" : ""}`.trim()} onClick={() => onSelectRow(rid)}>
                    <td className="mono" style={{ textAlign: "center", color: "var(--muted)", fontSize: 13 }}>
                      {rid}
                    </td>
                    <td className="mono" style={{ fontWeight: 700, fontSize: 14 }}>
                      {r.plu || "-"}
                    </td>
                    <td style={{ fontWeight: 700, fontSize: 14 }}>
                      <div>{r.name || "-"}</div>
                      {r.model_name && r.model_name !== "-" && (
                        <div className="mono" style={{ fontSize: 11, color: "var(--primary)" }}>
                          Model: {r.model_name}
                        </div>
                      )}
                    </td>
                    <td className="mono" style={{ textAlign: "right", fontSize: 16, fontWeight: 800 }}>
                      {r.qty !== null && r.qty !== undefined ? Number(r.qty).toLocaleString("id-ID") : "—"}
                    </td>
                    <td style={{ textAlign: "center" }}>
                      {isQuar ? (
                        <span className="badge badge-amber">
                          <AlertTriangle size={12} />
                          CEK
                        </span>
                      ) : (
                        <span className="badge badge-emerald">
                          <Check size={12} />
                          OK
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </>
  );
}
