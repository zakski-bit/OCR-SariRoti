import React, { useEffect, useRef, useState } from "react";
import {
  ScanLine,
  ClipboardCheck,
  FileText,
  Save,
  Camera,
  Upload,
  Settings,
  AlertTriangle,
  RefreshCw,
  X,
  HelpCircle,
  CheckCircle2,
  FolderOpen,
  ChevronRight,
  ArrowRight,
  ArrowDown,
  Sparkles,
  PackageCheck,
  Layers,
} from "lucide-react";
import {
  classifyCameraKind,
  formatCameraLabel,
  sortCamerasForScan,
  buildVideoConstraintsCandidates,
} from "./utils/cameraUtils";
import ScanViewer from "./components/ScanViewer";
import AuditTable from "./components/AuditTable";
import QuickAuditPanel from "./components/QuickAuditPanel";
import BeritaAcaraPanel from "./components/BeritaAcaraPanel";
import SettingsModal from "./components/SettingsModal";
import { useCountUp } from "./utils/useCountUp";

export default function App() {
  const [showSplash, setShowSplash] = useState(true);
  const [splashStep, setSplashStep] = useState(0);
  const [activeTab, setActiveTab] = useState("scan"); // scan | audit | berita
  const [activeDocId, setActiveDocId] = useState(null);
  const [activeDoc, setActiveDoc] = useState(null);
  const [selectedRowId, setSelectedRowId] = useState(null);
  const [filterMode, setFilterMode] = useState("QUARANTINE"); // QUARANTINE | ALL
  const [saving, setSaving] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadElapsedSec, setUploadElapsedSec] = useState(0);
  const [toast, setToast] = useState(null);
  const [guardAction, setGuardAction] = useState(null); // null | "print" | "excel"
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraDevices, setCameraDevices] = useState([]);
  const [selectedCameraId, setSelectedCameraId] = useState("");
  const [cameraRes, setCameraRes] = useState("1080p"); // 720p | 1080p | 4k
  const [actualRes, setActualRes] = useState("");
  const [autoScanSec, setAutoScanSec] = useState(null);
  const [showAdvancedCamera, setShowAdvancedCamera] = useState(false);
  const [uvcBaseUrl, setUvcBaseUrl] = useState("");
  const [uvcStreamUrl, setUvcStreamUrl] = useState("");
  const [camScannerBw, setCamScannerBw] = useState(true);
  const [recentDocs, setRecentDocs] = useState([]);
  const [dragActive, setDragActive] = useState(false);
  const [lastSavedRowId, setLastSavedRowId] = useState(null);
  const [showPhotoTips, setShowPhotoTips] = useState(false);
  const [confettiKey, setConfettiKey] = useState(0);
  const [scanHintIdx, setScanHintIdx] = useState(0);

  const fileInputRef = useRef(null);
  const videoRef = useRef(null);
  const uvcImgRef = useRef(null);
  const paperOverlayRef = useRef(null);
  const streamRef = useRef(null);
  const uploadHandlerRef = useRef(null);

  useEffect(() => {
    if (activeTab !== "scan") return undefined;
    const tid = setInterval(() => setScanHintIdx((i) => (i + 1) % 3), 3400);
    return () => clearInterval(tid);
  }, [activeTab]);

  useEffect(() => {
    if (!confettiKey) return undefined;
    const tid = setTimeout(() => setConfettiKey(0), 2100);
    return () => clearTimeout(tid);
  }, [confettiKey]);

  useEffect(() => {
    if (!showSplash) return undefined;
    const t1 = setTimeout(() => setSplashStep(1), 650);
    const t2 = setTimeout(() => setSplashStep(2), 1300);
    const tid = setTimeout(() => setShowSplash(false), 2100);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
      clearTimeout(tid);
    };
  }, [showSplash]);

  useEffect(() => {
    document.documentElement.removeAttribute("data-theme");
    localStorage.removeItem("qc_theme");
  }, []);

  useEffect(() => {
    if (!uploading) {
      setUploadElapsedSec(0);
      return undefined;
    }
    setUploadElapsedSec(0);
    const tid = setInterval(() => {
      setUploadElapsedSec((s) => s + 1);
    }, 1000);
    return () => clearInterval(tid);
  }, [uploading]);

  const showToast = (message, type = "info", action = null) => {
    setToast({ message, type, action });
    setTimeout(() => setToast(null), action ? 4800 : 3400);
  };

  const loadDocument = async (docId) => {
    setActiveDocId(docId);
    const res = await fetch(`/api/documents/${docId}`);
    if (!res.ok) return;
    const doc = await res.json();
    setActiveDoc(doc);

    const rows = doc.rows || [];
    const firstQuar = rows.find((r) => String(r.status || "").includes("QUARANTINE") || r.qty === null);
    if (firstQuar) {
      setSelectedRowId(firstQuar.row_id || firstQuar.id);
      setFilterMode("QUARANTINE");
    } else if (rows.length > 0) {
      setSelectedRowId(rows[0].row_id || rows[0].id);
      setFilterMode("ALL");
    } else {
      setSelectedRowId(null);
    }
  };

  const loadRecentDocs = async () => {
    try {
      const res = await fetch("/api/documents");
      if (!res.ok) return;
      const data = await res.json();
      setRecentDocs((data.documents || []).slice(0, 4));
    } catch {
      // ignore background list error
    }
  };

  const loadInitialDocument = async (selectId = null) => {
    try {
      await loadRecentDocs();
      if (selectId) {
        await loadDocument(selectId);
      }
    } catch {
      showToast("Gagal terhubung ke server.", "warning");
    }
  };

  useEffect(() => {
    loadInitialDocument();
  }, []);

  useEffect(() => {
    if (activeTab === "scan") {
      loadRecentDocs();
    }
  }, [activeTab]);

  const recentDocsCount = useCountUp(recentDocs.length, 420);
  const recentTotalQty = useCountUp(
    recentDocs.reduce((s, d) => s + Number(d.total_qty || 0), 0),
    560
  );
  const recentReadyCount = useCountUp(
    recentDocs.filter((d) => Number(d.quarantined_count || 0) === 0).length,
    420
  );
  const scanHints = [
    "Mendukung format JPG atau PNG • Otomatis meluruskan kertas miring",
    "Pastikan keempat sudut tabel Form 4T terlihat jelas di kamera",
    "Hasil scan siap diperiksa di Audit lalu cetak PDF atau Excel",
  ];
  const rows = activeDoc?.rows || [];
  const quarCount = rows.filter((r) => String(r.status || "").includes("QUARANTINE") || r.qty === null).length;
  const totalQty = rows.reduce(
    (sum, r) => sum + (r.qty !== null && r.qty !== undefined && r.qty >= 0 ? Number(r.qty) : 0),
    0
  );
  const activeRow = rows.find((r) => (r.row_id || r.id) === selectedRowId) || rows[0] || null;

  const resolveDocImage = (doc) => {
    if (!doc) return "";
    if (doc.image_path) return `/${doc.image_path.replace(/^\//, "")}`;
    return "";
  };

  useEffect(() => {
    if (activeTab !== "audit" || settingsOpen || cameraOpen || !rows.length) return undefined;
    const onKeyDown = (e) => {
      const tag = (e.target?.tagName || "").toLowerCase();
      if (tag === "textarea" || tag === "select") return;
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        const idx = rows.findIndex((r) => (r.row_id || r.id) === selectedRowId);
        const nextIdx =
          e.key === "ArrowDown"
            ? (idx + 1) % rows.length
            : (idx <= 0 ? rows.length - 1 : idx - 1);
        setSelectedRowId(rows[nextIdx].row_id || rows[nextIdx].id);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeTab, settingsOpen, cameraOpen, rows, selectedRowId]);

  const handleSaveAndNext = async (rowId, payload) => {
    if (!activeDocId) return;
    setSaving(true);
    try {
      const res = await fetch(`/api/documents/${activeDocId}/rows/${rowId}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal menyimpan baris");
      const updated = data.document;
      setActiveDoc(updated);
      setLastSavedRowId(rowId);
      setTimeout(() => setLastSavedRowId((cur) => (cur === rowId ? null : cur)), 1150);

      const updatedRows = updated.rows || [];
      const remainingQuar = updatedRows.filter(
        (r) => String(r.status || "").includes("QUARANTINE") || r.qty === null
      ).length;

      if (remainingQuar === 0) {
        setConfettiKey((k) => k + 1);
        showToast("Semua baris sudah OK! Lanjut ke Berita Acara.", "success");
        setActiveTab("berita");
      } else {
        showToast(`Baris #${rowId} disimpan.`, "success");
        const curIdx = updatedRows.findIndex((r) => (r.row_id || r.id) === rowId);
        const nextQuarAfter = updatedRows
          .slice(curIdx + 1)
          .find((r) => String(r.status || "").includes("QUARANTINE") || r.qty === null);
        const anyQuar = updatedRows.find((r) => String(r.status || "").includes("QUARANTINE") || r.qty === null);
        const nextSeq = curIdx >= 0 && curIdx + 1 < updatedRows.length ? updatedRows[curIdx + 1] : null;
        const targetNext = nextQuarAfter || anyQuar || nextSeq;
        if (targetNext) setSelectedRowId(targetNext.row_id || targetNext.id);
      }
    } catch (err) {
      showToast(err.message, "warning");
    } finally {
      setSaving(false);
    }
  };

  const handlePrevRow = () => {
    if (rows.length === 0) return;
    const idx = rows.findIndex((r) => (r.row_id || r.id) === selectedRowId);
    const prevIdx = idx > 0 ? idx - 1 : rows.length - 1;
    setSelectedRowId(rows[prevIdx].row_id || rows[prevIdx].id);
  };

  const handleAddRow = async (payload) => {
    if (!activeDocId) return;
    setSaving(true);
    try {
      const res = await fetch(`/api/documents/${activeDocId}/rows`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal menambah baris");
      setActiveDoc(data.document);
      if (data.row_id) setSelectedRowId(data.row_id);
      showToast(`Baris #${data.row_id} ditambahkan.`, "success");
    } catch (err) {
      showToast(err.message, "warning");
    } finally {
      setSaving(false);
    }
  };

  const handleUploadFile = async (file, customRoisPayload = null) => {
    if (!file) return;
    setUploading(true);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("scan_mode", camScannerBw ? "camscanner_bw" : "original");
      if (customRoisPayload) {
        form.append("scan_rois", JSON.stringify(customRoisPayload));
      }
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal membaca foto");
      await loadDocument(data.doc_id || data.id);
      loadRecentDocs();
      setActiveTab("audit");
      const skewDeg = Math.abs(Number(data.deskew_angle || 0));
      const skewNote = skewDeg >= 1.5 ? ` • Diluruskan ${skewDeg.toFixed(1)}°` : "";
      showToast(
        `Selesai: ${data.total_rows} baris (${Number(data.total_qty || 0).toLocaleString("id-ID")} pcs)${skewNote}.`,
        "success"
      );
    } catch (err) {
      showToast(err.message || "Gagal mengunggah foto", "warning");
    } finally {
      setUploading(false);
    }
  };

  const handleFinalizeDb = async (force = false) => {
    if (!activeDocId) return;
    const res = await fetch(`/api/documents/${activeDocId}/finalize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ operator_name: "Operator QC", force }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || "Masih ada baris Perlu Cek.", "warning");
      return;
    }
    setConfettiKey((k) => k + 1);
    showToast(`Tersimpan (${Number(data.total_qty || 0).toLocaleString("id-ID")} pcs).`, "success", { label: "Lihat Folder", onClick: () => setSettingsOpen(true) });
  };

  const executePrintOrExcel = (kind) => {
    if (!activeDocId) return;
    if (kind === "print") window.open(`/api/documents/${activeDocId}/berita-acara`, "_blank");
    if (kind === "excel") window.location.href = `/api/documents/${activeDocId}/export/excel`;
  };

  const handleExportAttempt = (kind) => {
    if (quarCount > 0) {
      setGuardAction(kind);
    } else {
      executePrintOrExcel(kind);
    }
  };

  const refreshCameraList = async () => {
    let cams = [];
    if (navigator.mediaDevices?.enumerateDevices) {
      const allDevs = await navigator.mediaDevices.enumerateDevices();
      const rawCams = allDevs.filter((d) => d.kind === "videoinput");
      cams = sortCamerasForScan(rawCams);
    }
    try {
      const nativeRaw = window.TelpoDevice?.listAllCamerasJson?.();
      if (nativeRaw) {
        const nativeList = JSON.parse(nativeRaw);
        const usbCams = nativeList
          .filter((c) => c.type === "usb_uvc")
          .map((c) => ({
            deviceId: c.id,
            label: c.label || "USB UVC Camera",
            kind: "videoinput",
            isUsbUvc: true,
            vendorId: c.vendorId ?? -1,
            productId: c.productId ?? -1,
          }));
        cams = [...cams, ...usbCams];
      }
    } catch {
      // Ignore native bridge parse errors
    }
    setCameraDevices(cams);
    return cams;
  };

  useEffect(() => {
    if (!cameraOpen || !navigator.mediaDevices?.addEventListener) return undefined;
    const onChange = () => {
      refreshCameraList();
    };
    navigator.mediaDevices.addEventListener("devicechange", onChange);
    return () => navigator.mediaDevices.removeEventListener("devicechange", onChange);
  }, [cameraOpen]);

  // Reset auto-scan timer when camera closes
  useEffect(() => {
    if (!cameraOpen) {
      setAutoScanSec(null);
    }
  }, [cameraOpen]);

  // Auto-scan countdown timer
  useEffect(() => {
    if (autoScanSec === null) return undefined;
    if (autoScanSec <= 0) {
      setAutoScanSec(null);
      snapCamera();
      return undefined;
    }
    const tid = setTimeout(() => setAutoScanSec((s) => (s !== null ? s - 1 : null)), 1000);
    return () => clearTimeout(tid);
  }, [autoScanSec]);

  // Live paper quadrilateral detector overlay.
  // Seed = densest bright cell, then PCA oriented box refined by percentile projection.
  // Replaces the old extreme-point search, which locked onto bright background instead of paper.
  useEffect(() => {
    if (!cameraOpen) return undefined;
    const sampleCanvas = document.createElement("canvas");
    const SW = 192;
    const SH = 144;
    sampleCanvas.width = SW;
    sampleCanvas.height = SH;
    const sctx = sampleCanvas.getContext("2d", { willReadFrequently: true });
    let smoothed = null;

    const detectQuad = (luma) => {
      const total = SW * SH;
      const hist = new Uint32Array(256);
      for (let i = 0; i < total; i++) hist[luma[i]]++;
      // Threshold relative to the sheet's own brightness: paper is the brightest thing
      // in frame, so 86% of the 97th percentile keeps a bright counter out of the mask.
      let acc = 0;
      let p97 = 200;
      for (let v = 255; v >= 0; v--) {
        acc += hist[v];
        if (acc >= total * 0.03) {
          p97 = v;
          break;
        }
      }
      const thr = Math.max(90, Math.min(240, p97 * 0.86));
      const raw = new Uint8Array(total);
      for (let i = 0; i < total; i++) raw[i] = luma[i] >= thr ? 1 : 0;

      // 3x3 closing: printed text rows cut the sheet into strips at this resolution,
      // so fill the one-pixel gaps before looking for connected components.
      const dil = new Uint8Array(total);
      for (let y = 0; y < SH; y++) {
        for (let x = 0; x < SW; x++) {
          const i = y * SW + x;
          if (raw[i]) {
            dil[i] = 1;
            continue;
          }
          let hit = 0;
          for (let dy = -1; dy <= 1 && !hit; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx;
              const ny = y + dy;
              if (nx >= 0 && ny >= 0 && nx < SW && ny < SH && raw[ny * SW + nx]) {
                hit = 1;
                break;
              }
            }
          }
          dil[i] = hit;
        }
      }
      const mask = new Uint8Array(total);
      for (let y = 0; y < SH; y++) {
        for (let x = 0; x < SW; x++) {
          let keep = 1;
          for (let dy = -1; dy <= 1 && keep; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const nx = x + dx;
              const ny = y + dy;
              if (nx < 0 || ny < 0 || nx >= SW || ny >= SH || !dil[ny * SW + nx]) {
                keep = 0;
                break;
              }
            }
          }
          mask[y * SW + x] = keep;
        }
      }

      // Candidate seeds: densest cells of a coarse grid (paper core, not a bright wall corner)
      const GX = 16;
      const GY = 12;
      const cw = SW / GX;
      const ch = SH / GY;
      const cells = [];
      for (let gy = 0; gy < GY; gy++) {
        for (let gx = 0; gx < GX; gx++) {
          const x0 = Math.floor(gx * cw);
          const x1 = Math.floor((gx + 1) * cw);
          const y0 = Math.floor(gy * ch);
          const y1 = Math.floor((gy + 1) * ch);
          let cnt = 0;
          for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (mask[y * SW + x]) cnt++;
          const score = cnt / Math.max(1, (x1 - x0) * (y1 - y0));
          if (score > 0.5) cells.push({ x: (x0 + x1) >> 1, y: (y0 + y1) >> 1, score });
        }
      }
      if (!cells.length) return null;
      cells.sort((a, b) => b.score - a.score);

      // Flood fill the brightest components and keep the biggest one: this is the sheet.
      // Without it, bright desk/wall pixels drag the centre and the PCA angle off.
      const seen = new Uint8Array(total);
      let bestComp = null;
      const stack = [];
      for (const cell of cells.slice(0, 8)) {
        const seed = cell.y * SW + cell.x;
        if (!mask[seed] || seen[seed]) continue;
        const comp = [];
        stack.length = 0;
        stack.push(seed);
        seen[seed] = 1;
        while (stack.length) {
          const i = stack.pop();
          comp.push(i);
          const x = i % SW;
          const y = (i / SW) | 0;
          if (x > 0 && mask[i - 1] && !seen[i - 1]) { seen[i - 1] = 1; stack.push(i - 1); }
          if (x < SW - 1 && mask[i + 1] && !seen[i + 1]) { seen[i + 1] = 1; stack.push(i + 1); }
          if (y > 0 && mask[i - SW] && !seen[i - SW]) { seen[i - SW] = 1; stack.push(i - SW); }
          if (y < SH - 1 && mask[i + SW] && !seen[i + SW]) { seen[i + SW] = 1; stack.push(i + SW); }
        }
        if (comp.length < total * 0.03) continue;
        if (!bestComp || comp.length > bestComp.length) bestComp = comp;
      }
      if (!bestComp) return null;

      // Convex hull of the sheet, then rotating calipers: the minimum-area rectangle is
      // the paper itself, unlike PCA + percentile trimming which ignores the boundary shape.
      const pts = [];
      for (const i of bestComp) pts.push([i % SW, (i / SW) | 0]);
      pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
      const lower = [];
      for (const p of pts) {
        while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
        lower.push(p);
      }
      const upper = [];
      for (let i = pts.length - 1; i >= 0; i--) {
        const p = pts[i];
        while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
        upper.push(p);
      }
      const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
      if (hull.length < 4) return null;

      let bestBox = null;
      let bestArea = Infinity;
      for (let i = 0; i < hull.length; i++) {
        const a = hull[i];
        const b = hull[(i + 1) % hull.length];
        const ex = b[0] - a[0];
        const ey = b[1] - a[1];
        const elen = Math.hypot(ex, ey);
        if (elen < 1e-6) continue;
        const ux = ex / elen;
        const uy = ey / elen;
        let uMin = Infinity;
        let uMax = -Infinity;
        let vMin = Infinity;
        let vMax = -Infinity;
        for (const p of hull) {
          const u = p[0] * ux + p[1] * uy;
          const v = -p[0] * uy + p[1] * ux;
          if (u < uMin) uMin = u;
          if (u > uMax) uMax = u;
          if (v < vMin) vMin = v;
          if (v > vMax) vMax = v;
        }
        const area = (uMax - uMin) * (vMax - vMin);
        if (area < bestArea) {
          bestArea = area;
          const pt = (u, v) => [u * ux - v * uy, u * uy + v * ux];
          bestBox = [pt(uMin, vMin), pt(uMax, vMin), pt(uMax, vMax), pt(uMin, vMax)];
        }
      }
      if (!bestBox) return null;
      let current = bestBox;

      // Grow each side outward onto the real paper edge: shadowed edges sit below thr,
      // so the oriented box converges slightly too small.
      const brightFrac = (a, b, nx, ny, shift) => {
        let hit = 0;
        const steps = 21;
        for (let s = 0; s < steps; s++) {
          const t = s / (steps - 1);
          const x = Math.round(a[0] + (b[0] - a[0]) * t + nx * shift);
          const y = Math.round(a[1] + (b[1] - a[1]) * t + ny * shift);
          if (x < 0 || y < 0 || x >= SW || y >= SH) return 0;
          if (luma[y * SW + x] >= edgeLimit) hit++;
        }
        return hit / steps;
      };
      const edgeLimit = Math.max(72, thr * 0.8);
      const maxShift = Math.round(Math.min(SW, SH) * 0.04);
      for (let pass = 0; pass < 2; pass++) {
        for (let e = 0; e < 4; e++) {
          const a = current[e];
          const b = current[(e + 1) % 4];
          const ex = b[0] - a[0];
          const ey = b[1] - a[1];
          const elen = Math.hypot(ex, ey);
          if (elen < 8) continue;
          const nx = ey / elen;
          const ny = -ex / elen;
          const cxm = (current[0][0] + current[1][0] + current[2][0] + current[3][0]) / 4;
          const cym = (current[0][1] + current[1][1] + current[2][1] + current[3][1]) / 4;
          const sign = ((a[0] + b[0]) / 2 - cxm) * nx + ((a[1] + b[1]) / 2 - cym) * ny >= 0 ? 1 : -1;
          let moved = 0;
          for (let k = 1; k <= maxShift; k++) {
            if (brightFrac(a, b, nx * sign, ny * sign, k) < 0.92) break;
            moved = k;
          }
          if (moved) {
            const dx = nx * sign * moved;
            const dy = ny * sign * moved;
            current[e] = [a[0] + dx, a[1] + dy];
            current[(e + 1) % 4] = [b[0] + dx, b[1] + dy];
          }
        }
      }

      // Reject implausible quads (too small / sliver / nearly the whole frame)
      const side = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
      const w1 = side(current[0], current[1]);
      const h1 = side(current[1], current[2]);
      const areaRatio = (w1 * h1) / (SW * SH);
      if (w1 < SW * 0.2 || h1 < SH * 0.2 || areaRatio < 0.1 || areaRatio > 0.95) return null;
      const aspect = Math.max(w1, h1) / Math.max(1, Math.min(w1, h1));
      if (aspect > 2.6) return null;
      return current;
    };

    const timer = setInterval(() => {
      const overlay = paperOverlayRef.current;
      const srcEl = uvcStreamUrl ? uvcImgRef.current : videoRef.current;
      if (!overlay || !srcEl) return;
      const srcW = uvcStreamUrl ? srcEl.naturalWidth : srcEl.videoWidth;
      const srcH = uvcStreamUrl ? srcEl.naturalHeight : srcEl.videoHeight;
      if (!srcW || !srcH) return;

      const rect = overlay.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      if (overlay.width !== Math.round(rect.width) || overlay.height !== Math.round(rect.height)) {
        overlay.width = Math.round(rect.width);
        overlay.height = Math.round(rect.height);
      }
      const octx = overlay.getContext("2d");
      octx.clearRect(0, 0, overlay.width, overlay.height);

      try {
        sctx.drawImage(srcEl, 0, 0, SW, SH);
        const imgData = sctx.getImageData(0, 0, SW, SH).data;
        const luma = new Uint8Array(SW * SH);
        for (let i = 0, p = 0; i < luma.length; i++, p += 4) {
          luma[i] = (imgData[p] * 77 + imgData[p + 1] * 150 + imgData[p + 2] * 29) >> 8;
        }

        const quad = detectQuad(luma);
        if (!quad) {
          smoothed = null;
          return;
        }

        // Map sample coordinates into the objectFit: contain box inside the overlay
        const scale = Math.min(overlay.width / srcW, overlay.height / srcH);
        const drawW = srcW * scale;
        const drawH = srcH * scale;
        const offX = (overlay.width - drawW) / 2;
        const offY = (overlay.height - drawH) / 2;
        const target = quad.map(([px, py]) => [offX + (px / SW) * drawW, offY + (py / SH) * drawH]);

        if (!smoothed) {
          smoothed = target;
        } else {
          // Drop the stale estimate instead of dragging it when the paper really moved
          const jump = Math.max(...target.map((p, i) => Math.hypot(p[0] - smoothed[i][0], p[1] - smoothed[i][1])));
          if (jump > 0.22 * Math.min(overlay.width, overlay.height)) {
            smoothed = target;
          } else {
            smoothed = smoothed.map((pt, idx) => [
              pt[0] * 0.7 + target[idx][0] * 0.3,
              pt[1] * 0.7 + target[idx][1] * 0.3,
            ]);
          }
        }

        octx.beginPath();
        octx.moveTo(smoothed[0][0], smoothed[0][1]);
        octx.lineTo(smoothed[1][0], smoothed[1][1]);
        octx.lineTo(smoothed[2][0], smoothed[2][1]);
        octx.lineTo(smoothed[3][0], smoothed[3][1]);
        octx.closePath();
        octx.fillStyle = "rgba(34, 197, 94, 0.10)";
        octx.fill();
        octx.lineWidth = 3;
        octx.strokeStyle = "#22c55e";
        octx.stroke();

        for (const [cx, cy] of smoothed) {
          octx.beginPath();
          octx.arc(cx, cy, 5, 0, Math.PI * 2);
          octx.fillStyle = "#22c55e";
          octx.fill();
        }
      } catch {
        // Ignore cross-origin or transient canvas draw errors
      }
    }, 160);

    return () => clearInterval(timer);
  }, [cameraOpen, uvcStreamUrl]);

  const getResDimensions = (preset) => {
    if (preset === "720p") return { width: { ideal: 1280 }, height: { ideal: 720 } };
    if (preset === "4k") return { width: { ideal: 3840 }, height: { ideal: 2160 } };
    return { width: { ideal: 1920 }, height: { ideal: 1080 } };
  };

  const startCameraStream = async (deviceId = "", resPreset = cameraRes) => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      // Android WebView needs longer cooldown (800ms) to release hardware camera
      await new Promise((resolve) => setTimeout(resolve, 800));
    }

    // If no explicit deviceId yet, prefer External physical camera (USB/OBSBOT/RGB) over Internal/Virtual
    let targetId = deviceId;
    if (!targetId) {
      const preCams = await refreshCameraList();
      const webCams = preCams.filter((c) => !c.isUsbUvc);
      const physical = webCams.filter((c) => classifyCameraKind(c.label) !== "virtual");
      const preferred =
        physical.find((c) => classifyCameraKind(c.label) === "external") ||
        physical[0] ||
        webCams[0];
      if (preferred?.deviceId) targetId = preferred.deviceId;
    }

    const resDims = getResDimensions(resPreset);
    const candidates = buildVideoConstraintsCandidates(targetId, resDims);
    let stream = null;
    let lastErr = null;
    for (const videoConstraint of candidates) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint });
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    // Fallback 1: tanpa deviceId constraint (pakai kamera manapun yang tersedia)
    if (!stream) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      } catch (_) { /* lanjut ke fallback 2 */ }
    }
    // Fallback 2: benar-benar minimal, tanpa constraint apapun
    if (!stream) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
      } catch (fallbackErr) {
        throw lastErr || fallbackErr || new Error("Kamera tidak merespons.");
      }
    }

    streamRef.current = stream;
    if (videoRef.current) {
      videoRef.current.srcObject = stream;
      videoRef.current.play?.().catch(() => {});
    }

    const activeTrack = stream.getVideoTracks()[0];
    const activeSettings = activeTrack?.getSettings ? activeTrack.getSettings() : {};
    const activeDeviceId = activeSettings.deviceId || targetId || "";
    if (activeSettings.width && activeSettings.height) {
      setActualRes(`${activeSettings.width}×${activeSettings.height}`);
    } else {
      setActualRes("");
    }

    const cams = await refreshCameraList();
    // After permission grants real device labels, switch once if a non-virtual external camera was hidden before
    if (!deviceId) {
      const activeCam = cams.find((c) => c.deviceId === activeDeviceId);
      const extAfter = cams.find(
        (c) => classifyCameraKind(c.label) === "external" && c.label
      );
      if (
        extAfter?.deviceId &&
        extAfter.deviceId !== activeDeviceId &&
        classifyCameraKind(activeCam?.label) !== "external"
      ) {
        return startCameraStream(extAfter.deviceId, resPreset);
      }
    }
    if (activeDeviceId) {
      setSelectedCameraId(activeDeviceId);
    } else if (cams.length > 0 && !targetId) {
      setSelectedCameraId(cams[0].deviceId);
    }
  };

  const openSelectedUsbUvc = (cam) => {
    if (!window.TelpoDevice?.startUsbUvcStream) {
      showToast("Bridge kamera USB UVC belum tersedia.", "warning");
      return false;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    try {
      const res = JSON.parse(
        window.TelpoDevice.startUsbUvcStream(cam?.vendorId ?? -1, cam?.productId ?? -1)
      );
      if (res?.baseUrl) {
        setCameraOpen(true);
        setUvcBaseUrl(res.baseUrl);
        setUvcStreamUrl(`${res.baseUrl}/mjpeg?t=${Date.now()}`);
        setActualRes("USB UVC");
        return true;
      }
      if (res?.error) {
        showToast(`Gagal memulai kamera USB UVC: ${res.error}`, "warning");
        return false;
      }
    } catch {
      // Handled below
    }
    showToast("Gagal memulai stream kamera USB UVC.", "warning");
    return false;
  };

  const openCamera = async () => {
    if (window.TelpoDevice?.isC50HDevice?.()) {
      window.TelpoDevice.openUvcScanner();
      return;
    }
    if (selectedCameraId?.startsWith("uvc:")) {
      const picked = cameraDevices.find((c) => c.deviceId === selectedCameraId);
      openSelectedUsbUvc(picked);
      return;
    }
    setCameraOpen(true);
    try {
      await startCameraStream(selectedCameraId, cameraRes);
    } catch (err) {
      const detail = err?.name || err?.message ? ` (${err.name || err.message})` : "";
      showToast(`Kamera tidak tersedia di perangkat ini.${detail}`, "warning");
      setCameraOpen(false);
    }
  };

  uploadHandlerRef.current = handleUploadFile;

  useEffect(() => {
    window.__onNativeScanDataUrl = async (dataUrl, filename = "c50h_uvc_scan.jpg") => {
      try {
        const res = await fetch(dataUrl);
        const blob = await res.blob();
        const file = new File([blob], filename, { type: "image/jpeg" });
        if (uploadHandlerRef.current) {
          await uploadHandlerRef.current(file);
        }
      } catch {
        showToast("Gagal memproses foto dari kamera USB.", "warning");
      }
    };
    return () => {
      delete window.__onNativeScanDataUrl;
    };
  }, []);

  const handleSelectCamera = async (newDeviceId) => {
    setSelectedCameraId(newDeviceId);
    if (newDeviceId?.startsWith("uvc:")) {
      const picked = cameraDevices.find((c) => c.deviceId === newDeviceId);
      openSelectedUsbUvc(picked);
      return;
    }
    setUvcStreamUrl("");
    setUvcBaseUrl("");
    window.TelpoDevice?.stopUsbUvcStream?.();
    try {
      await startCameraStream(newDeviceId, cameraRes);
      const picked = cameraDevices.find((c) => c.deviceId === newDeviceId);
      if (picked) {
        showToast(`Kamera aktif: ${formatCameraLabel(picked)}`, "success");
      }
    } catch {
      showToast("Gagal mengganti kamera (pastikan tidak dipakai aplikasi lain).", "warning");
    }
  };

  const handleSelectResolution = async (newRes) => {
    setCameraRes(newRes);
    if (selectedCameraId?.startsWith("uvc:")) return;
    try {
      await startCameraStream(selectedCameraId, newRes);
    } catch {
      showToast("Resolusi ini tidak didukung kamera.", "warning");
    }
  };

  const closeCamera = () => {
    setAutoScanSec(null);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setUvcStreamUrl("");
    setUvcBaseUrl("");
    window.TelpoDevice?.stopUsbUvcStream?.();
    setCameraOpen(false);
  };

  const snapCamera = async () => {
    if (uvcBaseUrl) {
      try {
        const resp = await fetch(`${uvcBaseUrl}/snap.jpg?t=${Date.now()}`);
        if (resp.ok) {
          const blob = await resp.blob();
          const file = new File([blob], `scan_uvc_${Date.now()}.jpg`, { type: "image/jpeg" });
          closeCamera();
          handleUploadFile(file);
          return;
        }
      } catch {
        // Fallback to drawing img element
      }
      const img = uvcImgRef.current;
      if (img && img.naturalWidth > 0) {
        const canvas = document.createElement("canvas");
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        const ctx = canvas.getContext("2d");
        ctx.filter = "contrast(1.12) brightness(1.03)";
        ctx.drawImage(img, 0, 0);
        canvas.toBlob(
          (blob) => {
            if (blob) {
              const file = new File([blob], `scan_uvc_${Date.now()}.jpg`, { type: "image/jpeg" });
              closeCamera();
              handleUploadFile(file);
            }
          },
          "image/jpeg",
          0.95
        );
        return;
      }
      showToast("Kamera USB belum siap, tunggu sebentar.", "warning");
      return;
    }
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    const ctx = canvas.getContext("2d");
    ctx.filter = "contrast(1.12) brightness(1.03)";
    ctx.drawImage(video, 0, 0);
    canvas.toBlob(
      (blob) => {
        if (blob) {
          const file = new File([blob], `scan_${Date.now()}.jpg`, { type: "image/jpeg" });
          closeCamera();
          handleUploadFile(file);
        }
      },
      "image/jpeg",
      0.95
    );
  };

  return (
    <div className="kiosk-shell">
      {showSplash && (
        <div className="splash-overlay" role="dialog" aria-label="Selamat Datang di Baca Retur">
          <div className="splash-card">
            <div className="splash-radar-wrap">
              <span className="splash-radar-ring" aria-hidden="true" />
              <span className="splash-radar-ring is-delayed" aria-hidden="true" />
              <svg className="anim-float" width="144" height="114" viewBox="0 0 164 128" fill="none" aria-hidden="true">
              <ellipse cx="82" cy="68" rx="64" ry="48" fill="#eaf1f6" />
              <circle cx="48" cy="40" r="22" fill="#e6f5f2" opacity="0.85" />
              <path className="anim-twinkle" d="M116 20l2.2 5.2L123.5 27l-5.3 1.8-2.2 5.2-2.2-5.2-5.3-1.8 5.3-1.8L116 20Z" fill="#d9b991" />
              <path className="anim-twinkle-delay" d="M38 92l1.6 3.6 3.7 1.3-3.7 1.3-1.6 3.6-1.6-3.6-3.7-1.3 3.7-1.3L38 92Z" fill="#d9b991" />
              <g transform="rotate(-11 58 64)">
                <rect x="28" y="22" width="60" height="78" rx="7" fill="#e5d3b3" stroke="#1e293b" strokeWidth="2.4" />
                <rect x="34" y="30" width="48" height="63" rx="3.5" fill="#ffffff" stroke="#1e293b" strokeWidth="1.5" />
                <rect x="46" y="16" width="24" height="11" rx="4" fill="#cbd5e1" stroke="#1e293b" strokeWidth="2.2" />
                <path d="M41 51v-6h6M69 45h6v6M41 69v6h6M69 75h6v-6" stroke="#10b981" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                <path d="M46 50v20M50 50v20M53 50v20M57 50v20M60 50v20M64 50v20M68 50v20M71 50v20" stroke="#1e293b" strokeWidth="1.9" strokeLinecap="round" />
                <path d="M40 60h36" stroke="#10b981" strokeWidth="2.4" strokeLinecap="round" />
              </g>
              <g transform="rotate(9 102 72)">
                <rect x="74" y="36" width="56" height="70" rx="6" fill="#ffffff" stroke="#1e293b" strokeWidth="2.4" />
                <path d="M83 47h24" stroke="#94a3b8" strokeWidth="2.4" strokeLinecap="round" />
                <path d="M83 53h38" stroke="#cbd5e1" strokeWidth="2" strokeLinecap="round" />
                <rect x="83" y="60" width="38" height="28" rx="2" fill="#f8fafc" stroke="#94a3b8" strokeWidth="1.4" />
                <rect x="83" y="60" width="38" height="7" rx="1" fill="#e6f5f2" />
                <path d="M83 67h38M83 74h38M83 81h38M97 60v28M110 60v28" stroke="#cbd5e1" strokeWidth="1.2" />
                <path d="m108 95 4.2 4.2 8.5-8.6" stroke="#0d9488" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
              </g>
            </svg>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <svg width="32" height="32" viewBox="0 0 36 36" fill="none" aria-hidden="true">
                <path d="M18 4.5 29.5 10.5v13.2L18 29.5 6.5 23.7V10.5L18 4.5Z" fill="#e6f5f2" stroke="#1e293b" strokeWidth="2" strokeLinejoin="round" />
                <path d="M6.5 10.5 18 16.5l11.5-6M18 16.5v13" stroke="#1e293b" strokeWidth="1.9" strokeLinejoin="round" />
                <circle cx="26.5" cy="25.5" r="6.2" fill="#0d9488" stroke="#ffffff" strokeWidth="1.8" />
                <path d="m23.8 25.5 1.9 1.9 3.6-3.7" stroke="#ffffff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <strong className="title-reveal" style={{ fontSize: 26, letterSpacing: "-0.02em", color: "#0f172a" }}>
                Baca <span style={{ color: "var(--emerald-ink)" }}>Retur</span>
              </strong>
            </div>
            <span className="badge badge-emerald" style={{ fontSize: 12.5, padding: "4px 12px" }}>
              <Sparkles size={13} />
              <span>
                {(() => {
                  const h = new Date().getHours();
                  if (h < 11) return "Selamat Pagi • Siap Scan Form 4T";
                  if (h < 15) return "Selamat Siang • Siap Scan Form 4T";
                  if (h < 19) return "Selamat Sore • Siap Scan Form 4T";
                  return "Selamat Malam • Siap Scan Form 4T";
                })()}
              </span>
            </span>
            <p key={splashStep} className="text-swap-in" style={{ margin: 0, fontSize: 15, color: "var(--muted)", lineHeight: 1.45, fontWeight: 600 }}>
              {splashStep === 0
                ? "Menyiapkan kamera & pemindai..."
                : splashStep === 1
                ? "Memuat katalog roti & folder..."
                : "Siap memeriksa Form 4T!"}
            </p>
            <div className="splash-progress-track">
              <div className="splash-progress-fill" />
            </div>
            <button
              type="button"
              className="btn btn-emerald"
              style={{ marginTop: 6, minHeight: 44, padding: "8px 24px", fontSize: 14.5 }}
              onClick={() => setShowSplash(false)}
            >
              Mulai Scan
            </button>
          </div>
        </div>
      )}
      {/* Clean Elder-Friendly Header: 3 Main Menus + Simpan DB + Settings Gear */}
      <header className="kiosk-header">
        <div className="kiosk-header-inner">
          <div className="brand-group" onClick={() => setActiveTab("scan")} role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") setActiveTab("scan"); }} title="Kembali ke Menu 1 (Scan)">
            <div className="brand-mark" aria-hidden="true">
              <svg width="36" height="36" viewBox="0 0 36 36" fill="none">
                <path d="M18 4.5 29.5 10.5v13.2L18 29.5 6.5 23.7V10.5L18 4.5Z" fill="#e6f5f2" stroke="#1e293b" strokeWidth="2" strokeLinejoin="round" />
                <path d="M6.5 10.5 18 16.5l11.5-6M18 16.5v13" stroke="#1e293b" strokeWidth="1.9" strokeLinejoin="round" />
                <path d="M12.2 7.5 23.8 13.5" stroke="#0d9488" strokeWidth="2" strokeLinecap="round" />
                <circle cx="26.5" cy="25.5" r="6.2" fill="#0d9488" stroke="#ffffff" strokeWidth="1.8" />
                <path d="m23.8 25.5 1.9 1.9 3.6-3.7" stroke="#ffffff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </div>
            <strong style={{ fontSize: 20, letterSpacing: "-0.015em", color: "#0f172a" }}>Baca <span style={{ color: "var(--emerald-ink)" }}>Retur</span></strong>
          </div>

          <nav className="nav-tabs" aria-label="Menu Utama">
            <button
              type="button"
              className={`nav-tab ${activeTab === "scan" ? "is-active" : ""}`}
              onClick={() => setActiveTab("scan")}
            >
              <ScanLine size={18} />
              <span>1. Scan</span>
            </button>
            <span
              className={`nav-step-arrow ${activeTab === "scan" && activeDocId ? "is-next" : ""}`}
              aria-hidden="true"
            >
              <ArrowRight size={15} />
            </span>
            <button
              type="button"
              className={`nav-tab ${activeTab === "audit" ? "is-active" : ""}`}
              onClick={() => setActiveTab("audit")}
            >
              <ClipboardCheck size={18} />
              <span>2. Audit</span>
              {quarCount > 0 && (
                <span className="badge badge-amber">{quarCount.toLocaleString("id-ID")}</span>
              )}
            </button>
            <span
              className={`nav-step-arrow ${activeTab === "audit" && activeDocId && quarCount === 0 ? "is-next" : ""}`}
              aria-hidden="true"
            >
              <ArrowRight size={15} />
            </span>
            <button
              type="button"
              className={`nav-tab ${activeTab === "berita" ? "is-active" : ""} ${activeTab === "audit" && activeDocId && quarCount === 0 ? "is-ready-halo" : ""}`}
              onClick={() => setActiveTab("berita")}
            >
              <FileText size={18} />
              <span>3. Berita Acara</span>
            </button>
          </nav>

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            {activeDocId && (
              <button
                type="button"
                className={`btn btn-emerald ${quarCount === 0 ? "is-ready-halo" : ""}`}
                style={{ minHeight: 42, padding: "8px 18px", fontSize: 14 }}
                onClick={() => handleFinalizeDb(quarCount === 0)}
              >
                <Save size={17} />
                <span>SIMPAN</span>
              </button>
            )}
            <button
              type="button"
              className="btn"
              style={{ minHeight: 42, minWidth: 44, padding: "8px 12px" }}
              onClick={() => setSettingsOpen(true)}
              aria-label="Pengaturan"
              title="Pengaturan & Cetak"
            >
              <Settings size={19} />
            </button>
          </div>
        </div>
      </header>

      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        style={{ display: "none" }}
        onChange={(e) => {
          handleUploadFile(e.target.files?.[0]);
          e.target.value = "";
        }}
      />

      <main className="workbench-main">
        {/* MENU 1: SCAN (Warm Guided Flow, zero duplicate header strip, large readable controls) */}
        {activeTab === "scan" && (
          <div className="scan-hero-wrap view-enter">
            <div className="panel-card scan-drop-card">
              <div
                className={`scan-dropzone ${dragActive ? "is-dragging" : ""}`}
                style={{ position: "relative" }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  const dropped = e.dataTransfer?.files?.[0];
                  if (!uploading && dropped) handleUploadFile(dropped);
                }}
              >
                <span className="vf-corner vf-tl" aria-hidden="true" />
                <span className="vf-corner vf-tr" aria-hidden="true" />
                <span className="vf-corner vf-bl" aria-hidden="true" />
                <span className="vf-corner vf-br" aria-hidden="true" />
                <div style={{ position: "absolute", top: 14, right: 16, display: "inline-flex", alignItems: "center", gap: 6, background: "#ffffff", border: "1px solid var(--line)", padding: "4px 10px", borderRadius: 999, fontSize: 12, fontWeight: 700, color: "var(--emerald-ink)" }}>
                  <span className="live-dot" />
                  <span>Siap Memindai</span>
                </div>
                <svg className="scan-hero-svg" width="164" height="128" viewBox="0 0 164 128" fill="none" aria-hidden="true">
                  {/* Soft ambient backdrop */}
                  <ellipse cx="82" cy="68" rx="64" ry="48" fill="#eaf1f6" />
                  <circle cx="48" cy="40" r="22" fill="#e6f5f2" opacity="0.85" />
                  {/* Sparkles */}
                  <path className="anim-twinkle" d="M116 20l2.2 5.2L123.5 27l-5.3 1.8-2.2 5.2-2.2-5.2-5.3-1.8 5.3-1.8L116 20Z" fill="#d9b991" />
                  <path className="anim-twinkle-delay" d="M38 92l1.6 3.6 3.7 1.3-3.7 1.3-1.6 3.6-1.6-3.6-3.7-1.3 3.7-1.3L38 92Z" fill="#d9b991" />
                  <circle cx="136" cy="44" r="2.2" fill="#cbd5e1" />
                  <circle cx="28" cy="52" r="2" fill="#cbd5e1" />
                  {/* Animated curved guide arrow */}
                  <g className="anim-float">
                    <path d="M112 31c10 2 16 10 14 21" stroke="#0d9488" strokeOpacity="0.45" strokeWidth="2.4" strokeLinecap="round" />
                    <path d="m122 48 4 5.5 5.2-4.5" stroke="#0d9488" strokeOpacity="0.45" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                  </g>
                  {/* Left Clipboard + Barcode + Green Scanner Frame */}
                  <g transform="rotate(-11 58 64)">
                    <rect x="28" y="22" width="60" height="78" rx="7" fill="#e5d3b3" stroke="#1e293b" strokeWidth="2.4" />
                    <rect x="34" y="30" width="48" height="63" rx="3.5" fill="#ffffff" stroke="#1e293b" strokeWidth="1.5" />
                    <rect x="46" y="16" width="24" height="11" rx="4" fill="#cbd5e1" stroke="#1e293b" strokeWidth="2.2" />
                    <circle cx="58" cy="21.5" r="1.8" fill="#475569" />
                    {/* Green scanner corner brackets */}
                    <path d="M41 51v-6h6M69 45h6v6M41 69v6h6M69 75h6v-6" stroke="#10b981" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                    {/* Barcode bars */}
                    <path d="M46 50v20M50 50v20M53 50v20M57 50v20M60 50v20M64 50v20M68 50v20M71 50v20" stroke="#1e293b" strokeWidth="1.9" strokeLinecap="round" />
                    {/* Animated laser scan line */}
                    <path className="anim-laser" d="M40 60h36" stroke="#10b981" strokeWidth="2.6" strokeLinecap="round" />
                  </g>
                  {/* Right Form 4T Paper + Table + Green Checkmark */}
                  <g transform="rotate(9 102 72)">
                    <rect x="74" y="36" width="56" height="70" rx="6" fill="#ffffff" stroke="#1e293b" strokeWidth="2.4" />
                    <path d="M83 47h24" stroke="#94a3b8" strokeWidth="2.4" strokeLinecap="round" />
                    <path d="M83 53h38" stroke="#cbd5e1" strokeWidth="2" strokeLinecap="round" />
                    {/* Form 4T table grid */}
                    <rect x="83" y="60" width="38" height="28" rx="2" fill="#f8fafc" stroke="#94a3b8" strokeWidth="1.4" />
                    <rect x="83" y="60" width="38" height="7" rx="1" fill="#dbeafe" />
                    <path d="M83 67h38M83 74h38M83 81h38M97 60v28M110 60v28" stroke="#cbd5e1" strokeWidth="1.2" />
                    {/* Green check badge on bottom right of sheet */}
                    <path d="m108 95 4.2 4.2 8.5-8.6" stroke="#0d9488" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" />
                  </g>
                </svg>

                <p style={{ margin: 0, color: "var(--ink)", fontSize: 16, fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 8 }}>
                  <span key={dragActive ? "drag" : "idle"} className="text-swap-in">{dragActive ? "Lepaskan foto Form 4T di sini!" : "Seret dan letakkan foto Form 4T di sini, atau"}</span>
                  <span className="anim-arrow-down" style={{ color: "var(--emerald)" }} aria-hidden="true">
                    <ArrowDown size={18} />
                  </span>
                </p>

                <div style={{ display: "flex", gap: 12, flexWrap: "wrap", justifyContent: "center" }}>
                  <button
                    type="button"
                    className="btn btn-sky"
                    style={{ minHeight: 50, padding: "10px 24px", fontSize: 15 }}
                    disabled={uploading}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload size={19} />
                    <span>{uploading ? "MEMBACA KERTAS..." : "PILIH FOTO KERTAS"}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-emerald btn-sheen"
                    style={{ minHeight: 50, padding: "10px 24px", fontSize: 15 }}
                    onClick={openCamera}
                  >
                    <Camera size={19} />
                    <span>BUKA KAMERA</span>
                  </button>
                </div>

                <span key={scanHintIdx} className="text-swap-in" style={{ fontSize: 13, color: "var(--muted)", minHeight: 20 }}>
                  {scanHints[scanHintIdx]}
                </span>

                <button
                  type="button"
                  className="btn"
                  style={{ minHeight: 34, padding: "4px 12px", fontSize: 12.5, borderRadius: 999 }}
                  onClick={() => setShowPhotoTips((v) => !v)}
                >
                  <HelpCircle size={14} />
                  <span>{showPhotoTips ? "Tutup Tips Foto" : "Tips Foto Jelas"}</span>
                </button>

                {showPhotoTips && (
                  <div
                    style={{
                      width: "100%",
                      maxWidth: 540,
                      background: "#ffffff",
                      border: "1px solid var(--line)",
                      borderRadius: 12,
                      padding: "12px 16px",
                      textAlign: "left",
                      fontSize: 13,
                      color: "var(--ink)",
                      display: "grid",
                      gap: 6,
                    }}
                  >
                    <div><strong>1. Cahaya terang:</strong> Pastikan angka Qty tidak tertutup bayangan tangan.</div>
                    <div><strong>2. Kertas rata:</strong> Luruskan lipatan kertas sebelum difoto.</div>
                    <div><strong>3. Tabel utuh:</strong> Pastikan keempat sudut tabel Form 4T terlihat di layar.</div>
                  </div>
                )}
              </div>
            </div>

            <div className="scan-stats-strip">
              <div className="scan-stat-card">
                <div className="scan-stat-icon" style={{ background: "#e6f5f2", color: "#0f766e" }}>
                  <Layers size={20} />
                </div>
                <div>
                  <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--muted)", textTransform: "uppercase" }}>Dokumen Terakhir</div>
                  <strong className="mono" style={{ fontSize: 19, color: "var(--ink)" }}>{recentDocsCount} Form</strong>
                </div>
              </div>
              <div className="scan-stat-card">
                <div className="scan-stat-icon" style={{ background: "#fef3c7", color: "#92400e" }}>
                  <PackageCheck size={20} />
                </div>
                <div>
                  <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--muted)", textTransform: "uppercase" }}>Total Roti Terhitung</div>
                  <strong className="mono" style={{ fontSize: 19, color: "var(--ink)" }}>
                    {recentTotalQty.toLocaleString("id-ID")} pcs
                  </strong>
                </div>
              </div>
              <div className="scan-stat-card">
                <div className="scan-stat-icon" style={{ background: "#e6f5f2", color: "#0f766e" }}>
                  <CheckCircle2 size={20} />
                </div>
                <div>
                  <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--muted)", textTransform: "uppercase" }}>Siap Cetak</div>
                  <strong className="mono" style={{ fontSize: 19, color: "var(--emerald-ink)" }}>
                    {recentReadyCount} Selesai
                  </strong>
                </div>
              </div>
            </div>

            <div className="panel-card">
              <div className="panel-head">
                <strong style={{ fontSize: 15 }}>Terakhir Dipindai</strong>
                <span className="badge badge-neutral">{recentDocs.length} Dokumen</span>
              </div>
              {recentDocs.length === 0 ? (
                <div style={{ padding: "18px 16px", color: "var(--muted)", fontSize: 14, textAlign: "center" }}>
                  Belum ada riwayat scan tersimpan. Mulai dengan memilih foto atau membuka kamera.
                </div>
              ) : (
                <div className="recent-scan-list">
                  {recentDocs.map((d, idx) => {
                    const qCnt = Number(d.quarantined_count || 0);
                    return (
                      <button
                        key={d.id}
                        type="button"
                        className="recent-scan-row stagger-row"
                        style={{ animationDelay: `${idx * 65}ms` }}
                        onClick={async () => {
                          await loadDocument(d.id);
                          setActiveTab("audit");
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0 }}>
                          <div className="recent-doc-thumb" aria-hidden="true">
                            <svg width="24" height="28" viewBox="0 0 24 28" fill="none">
                              <rect x="2" y="2" width="20" height="24" rx="2.5" fill="#ffffff" stroke="#cbd5e1" strokeWidth="1.4" />
                              <path d="M6 7h12M6 11h12" stroke="#64748b" strokeWidth="1.4" strokeLinecap="round" />
                              <rect x="6" y="14" width="12" height="8" rx="1" fill="#f1f5f9" stroke="#cbd5e1" strokeWidth="1" />
                              <path d="M6 18h12M11 14v8" stroke="#cbd5e1" strokeWidth="1" />
                            </svg>
                          </div>
                          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", minWidth: 0 }}>
                            <strong style={{ fontSize: 14.5, color: "var(--ink)" }}>{d.name || d.id}</strong>
                            <span style={{ fontSize: 13.5, color: "var(--muted)" }}>
                              • {qCnt > 0 ? `${qCnt} Perlu Cek` : "Berhasil Dipindai"} •{" "}
                              {Number(d.total_rows || 0).toLocaleString("id-ID")} Baris •{" "}
                              <strong className="mono" style={{ color: "var(--ink)" }}>
                                {Number(d.total_qty || 0).toLocaleString("id-ID")} pcs
                              </strong>
                            </span>
                          </div>
                        </div>
                        {qCnt > 0 ? (
                          <span className="badge badge-amber" style={{ fontSize: 12.5, padding: "4px 10px" }}>
                            {qCnt} Perlu Cek
                          </span>
                        ) : (
                          <span className="recent-check-seal" title="Berhasil Dipindai" aria-label="Berhasil Dipindai">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                              <circle cx="12" cy="12" r="10" fill="#0d9488" />
                              <path d="m8 12.2 2.8 2.8 5.4-5.6" stroke="#ffffff" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                            </svg>
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {/* MENU 2: AUDIT (Full-height split workbench focused solely on active sheet) */}
        {activeTab === "audit" && (
          <div className="split-workbench view-enter">
            <ScanViewer
              imageUrl={resolveDocImage(activeDoc)}
              activeRow={activeRow}
              totalRows={rows.length}
              onSwitchUploadTab={() => setActiveTab("scan")}
            />

            <div className="panel-card">
              <AuditTable
                rows={rows}
                totalQty={totalQty}
                selectedRowId={selectedRowId}
                lastSavedRowId={lastSavedRowId}
                filterMode={filterMode}
                onFilterChange={setFilterMode}
                onSelectRow={(rid) => setSelectedRowId(rid)}
              />
              <QuickAuditPanel
                row={activeRow}
                saving={saving}
                quarCount={quarCount}
                onSaveAndNext={handleSaveAndNext}
                onPrevRow={handlePrevRow}
                onAddRow={handleAddRow}
              />
            </div>
          </div>
        )}

        {/* MENU 3: BERITA ACARA (Identitas Form 4T, Tempat/Tgl & 3 Kolom TTD) */}
        {activeTab === "berita" && (
          <div className="view-enter"><BeritaAcaraPanel
            activeDoc={activeDoc}
            activeDocId={activeDocId}
            onDocUpdated={setActiveDoc}
            onExportAttempt={handleExportAttempt}
            onToast={showToast}
            onSwitchScanTab={() => setActiveTab("scan")}
          /></div>
        )}
      </main>

      {/* Settings Modal (Cetak PDF / Excel + Database + Self-Learning) */}
      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        activeDocId={activeDocId}
        activeDocName={activeDoc?.name}
        onExportAttempt={handleExportAttempt}
        onToast={showToast}
      />

      {/* Guardrail Modal for Unaudited Quarantine Rows */}
      {guardAction && (
        <div className="modal-backdrop">
          <div className="modal-box">
            <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 10 }}>
              <AlertTriangle size={24} color="var(--amber)" />
              <strong style={{ fontSize: 17 }}>Masih Ada {quarCount} Baris Perlu Cek</strong>
            </div>
            <p style={{ margin: "0 0 18px", color: "var(--muted)", fontSize: 14 }}>
              Tetap lanjutkan {guardAction === "print" ? "Cetak PDF" : "Unduh Excel"}?
            </p>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 10 }}>
              <button type="button" className="btn" onClick={() => setGuardAction(null)}>
                Periksa Dulu
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  const act = guardAction;
                  setGuardAction(null);
                  executePrintOrExcel(act);
                }}
              >
                Lanjutkan
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Kamera Scanner — Tampilan Sederhana Ramah Operator / Orang Tua */}
      {cameraOpen && (
        <div className="modal-backdrop">
          <div className="modal-box" style={{ maxWidth: 680, padding: 20, borderRadius: 16 }}>
            {/* Header Sederhana + Logo SVG */}
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14, gap: 10 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                <div
                  style={{
                    width: 44,
                    height: 44,
                    borderRadius: 12,
                    background: "#ecfdf5",
                    border: "1.5px solid #a7f3d0",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    flexShrink: 0,
                  }}
                >
                  <svg width="26" height="26" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <rect x="4" y="3" width="16" height="18" rx="3" stroke="#047857" strokeWidth="2.2" />
                    <path d="M8 8h8M8 12h8M8 16h5" stroke="#047857" strokeWidth="2.2" strokeLinecap="round" />
                  </svg>
                </div>
                <div style={{ fontSize: 21, fontWeight: 800, color: "#0f172a", lineHeight: 1.2 }}>
                  Foto Surat Retur
                </div>
              </div>

              <button
                type="button"
                className="btn"
                style={{ minHeight: 46, padding: "0 16px", fontSize: 15, fontWeight: 700, borderRadius: 12 }}
                onClick={() => {
                  setShowAdvancedCamera(false);
                  closeCamera();
                }}
              >
                <X size={18} />
                <span>Tutup</span>
              </button>
            </div>

            {/* Pilihan Kamera + Tombol Pengaturan Dropdown di Atas (Tidak Melebar ke Bawah) */}
            <div
              style={{
                position: "relative",
                display: "flex",
                alignItems: "center",
                gap: 8,
                marginBottom: 12,
              }}
            >
              <select
                className="field-input"
                style={{
                  flex: "1 1 auto",
                  minHeight: 44,
                  fontSize: 14,
                  fontWeight: 700,
                  borderRadius: 10,
                }}
                value={selectedCameraId}
                onChange={(e) => handleSelectCamera(e.target.value)}
                aria-label="Pilih Kamera Internal atau Eksternal"
              >
                {cameraDevices.length === 0 ? (
                  <option value="">Mencari kamera...</option>
                ) : (
                  cameraDevices.map((cam, idx) => (
                    <option key={cam.deviceId || idx} value={cam.deviceId}>
                      {formatCameraLabel(cam, idx)}
                    </option>
                  ))
                )}
              </select>

              <button
                type="button"
                className="btn"
                style={{ minHeight: 44, minWidth: 44, padding: "0 12px", borderRadius: 10 }}
                onClick={refreshCameraList}
                title="Muat ulang daftar kamera"
                aria-label="Muat ulang daftar kamera"
              >
                <RefreshCw size={17} />
              </button>

              <button
                type="button"
                className={`btn ${showAdvancedCamera ? "btn-primary" : ""}`}
                style={{ minHeight: 44, minWidth: 44, padding: "0 12px", borderRadius: 10 }}
                onClick={() => setShowAdvancedCamera((v) => !v)}
                aria-label="Pengaturan Kamera"
                aria-expanded={showAdvancedCamera}
                title="Pengaturan Kamera"
              >
                <Settings size={18} />
              </button>

              {/* Popover Dropdown Pengaturan Kamera (Mengambang Rapi) */}
              {showAdvancedCamera && (
                <div
                  role="menu"
                  aria-label="Menu Pengaturan Kamera"
                  style={{
                    position: "absolute",
                    top: "calc(100% + 6px)",
                    right: 0,
                    zIndex: 35,
                    width: 260,
                    padding: 12,
                    borderRadius: 12,
                    background: "#ffffff",
                    border: "1px solid #cbd5e1",
                    boxShadow: "0 12px 28px rgba(15, 23, 42, 0.22)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 8,
                  }}
                >
                  <div style={{ fontSize: 12.5, fontWeight: 800, color: "#475569", textTransform: "uppercase" }}>
                    Pengaturan Kamera {actualRes ? `(${actualRes})` : ""}
                  </div>
                  <div>
                    <label className="field-label" htmlFor="cam-res-select">Resolusi</label>
                    <select
                      id="cam-res-select"
                      className="field-input"
                      style={{ minHeight: 38 }}
                      value={cameraRes}
                      onChange={(e) => handleSelectResolution(e.target.value)}
                    >
                      <option value="720p">HD (720p)</option>
                      <option value="1080p">Full HD (1080p)</option>
                      <option value="4k">Ultra HD (4K)</option>
                    </select>
                  </div>
                  <button
                    type="button"
                    className={`btn ${autoScanSec !== null ? "btn-primary" : ""}`}
                    style={{ width: "100%", minHeight: 38, justifyContent: "space-between", fontSize: 13.5 }}
                    onClick={() => {
                      setAutoScanSec(autoScanSec === null ? 3 : null);
                      setShowAdvancedCamera(false);
                    }}
                  >
                    <span>Auto-Scan 3 Detik</span>
                    <strong>{autoScanSec !== null ? "ON" : "OFF"}</strong>
                  </button>
                </div>
              )}
            </div>

            {/* Area Kamera Bersih Tanpa Kotak Label Warna */}
            <div style={{ display: "flex", justifyContent: "center", borderRadius: 14, overflow: "hidden", background: "#0f172a" }}>
              <div style={{ position: "relative", width: "100%", minHeight: 280, lineHeight: 0, userSelect: "none" }}>
                {uvcStreamUrl ? (
                  <img
                    ref={uvcImgRef}
                    src={uvcStreamUrl}
                    crossOrigin="anonymous"
                    alt="Kamera USB UVC"
                    style={{
                      width: "100%",
                      display: "block",
                      minHeight: 280,
                      maxHeight: 350,
                      objectFit: "contain",
                      filter: "contrast(1.06)",
                    }}
                  />
                ) : (
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    style={{
                      width: "100%",
                      display: "block",
                      minHeight: 280,
                      maxHeight: 350,
                      objectFit: "contain",
                      filter: "contrast(1.06)",
                    }}
                  />
                )}
                <canvas
                  ref={paperOverlayRef}
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    pointerEvents: "none",
                  }}
                />
                <div
                  style={{
                    position: "absolute",
                    inset: "6% 14%",
                    border: "2px dashed rgba(255, 255, 255, 0.85)",
                    borderRadius: 12,
                    pointerEvents: "none",
                    display: "flex",
                    alignItems: "flex-end",
                    justifyContent: "center",
                    paddingBottom: 10,
                  }}
                >
                  <span
                    style={{
                      background: "rgba(15, 23, 42, 0.82)",
                      color: "#ffffff",
                      fontSize: 13.5,
                      fontWeight: 700,
                      padding: "5px 12px",
                      borderRadius: 999,
                    }}
                  >
                    {autoScanSec !== null
                      ? `Mengambil foto dalam ${autoScanSec}...`
                      : "Taruh kertas Form 4T di dalam bingkai"}
                  </span>
                </div>
              </div>
            </div>

            {/* 1 Tombol Utama Besar & Kontras Tinggi (Ramah Orang Tua) */}
            <div style={{ marginTop: 14 }}>
              <button
                type="button"
                className="btn btn-emerald"
                style={{
                  width: "100%",
                  minHeight: 56,
                  fontSize: 19,
                  fontWeight: 800,
                  borderRadius: 12,
                  justifyContent: "center",
                  gap: 10,
                }}
                onClick={snapCamera}
              >
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M4 8.5A2.5 2.5 0 0 1 6.5 6h2l1.2-1.8A1.5 1.5 0 0 1 11 3.5h2a1.5 1.5 0 0 1 1.3.7L15.5 6h2A2.5 2.5 0 0 1 20 8.5v9A2.5 2.5 0 0 1 17.5 20h-11A2.5 2.5 0 0 1 4 17.5v-9Z"
                    stroke="currentColor"
                    strokeWidth="2.2"
                  />
                  <circle cx="12" cy="12.5" r="3.5" stroke="currentColor" strokeWidth="2.2" />
                </svg>
                <span>AMBIL FOTO</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Pre-Loading Interaktif Saat Proses OCR Berjalan */}
      {uploading && (() => {
        const stages = [
          "Meluruskan & menjernihkan kertas Form 4T",
          "Membaca daftar nama roti & kolom Qty",
          "Memeriksa ulang angka buram & total nota",
          "Menyiapkan tabel Audit & Berita Acara",
        ];
        const activeStageIdx =
          uploadElapsedSec < 3 ? 0 : uploadElapsedSec < 9 ? 1 : uploadElapsedSec < 16 ? 2 : 3;
        const pct = Math.min(94, 14 + uploadElapsedSec * 4);
        return (
          <div className="modal-backdrop" role="status" aria-live="polite" aria-label="Sedang memproses foto Form 4T">
            <div className="modal-box" style={{ maxWidth: 460, padding: 24, borderRadius: 16 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 16, marginBottom: 16 }}>
                <div style={{ position: "relative", width: 64, height: 64, flexShrink: 0, display: "grid", placeItems: "center", background: "#e6f5f2", borderRadius: 16, border: "1px solid #a7f3d0" }}>
                  <svg width="44" height="48" viewBox="0 0 44 48" fill="none" aria-hidden="true">
                    <rect x="7" y="4" width="30" height="40" rx="4" fill="#ffffff" stroke="#1e293b" strokeWidth="2" />
                    <path d="M13 13h18M13 20h18M13 27h18M13 34h12" stroke="#cbd5e1" strokeWidth="2.2" strokeLinecap="round" />
                    <g className="preload-laser-bar">
                      <rect x="4" y="6" width="36" height="3.5" rx="1.75" fill="#10b981" />
                    </g>
                  </svg>
                </div>
                <div style={{ flex: 1 }}>
                  <div style={{ fontSize: 18.5, fontWeight: 800, color: "#0f172a", display: "flex", alignItems: "center", gap: 8 }}>
                    <span>Sedang Membaca Form 4T</span>
                    <span className="live-dot" />
                  </div>
                  <div style={{ fontSize: 13.5, color: "var(--muted)", marginTop: 3 }}>
                    Progres {pct}% &bull; <strong className="mono">{uploadElapsedSec} dtk</strong>
                  </div>
                </div>
              </div>

              <div className="qc-progress-track" style={{ marginBottom: 16 }}>
                <div className="qc-progress-fill" style={{ width: `${pct}%` }} />
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {stages.map((label, idx) => {
                  const done = idx < activeStageIdx;
                  const active = idx === activeStageIdx;
                  return (
                    <div
                      key={label}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 10,
                        padding: "7px 10px",
                        borderRadius: 8,
                        background: active ? "#e6f5f2" : done ? "#ecfdf5" : "#f8fafc",
                        border: `1px solid ${active ? "#a7f3d0" : done ? "#a7f3d0" : "#e2e8f0"}`,
                        fontSize: 13.5,
                        fontWeight: active || done ? 700 : 500,
                        color: active ? "#0f766e" : done ? "#065f46" : "#64748b",
                      }}
                    >
                      {done ? (
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <path d="M20 6 9 17l-5-5" stroke="#059669" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                      ) : active ? (
                        <svg className="qc-spinner" width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <circle cx="12" cy="12" r="9" stroke="#a7f3d0" strokeWidth="3" />
                          <path d="M12 3a9 9 0 0 1 9 9" stroke="#0d9488" strokeWidth="3" strokeLinecap="round" />
                        </svg>
                      ) : (
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <circle cx="12" cy="12" r="6" stroke="#cbd5e1" strokeWidth="2.2" />
                        </svg>
                      )}
                      <span style={{ flex: 1 }}>{label}</span>
                      {active && <span className="anim-arrow-right" style={{ color: "#0d9488" }} aria-hidden="true"><ArrowRight size={15} /></span>}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        );
      })()}

      {/* Lightweight Celebration Confetti */}
      {confettiKey > 0 && (
        <div key={confettiKey} className="confetti-layer" aria-hidden="true">
          {Array.from({ length: 24 }).map((_, i) => {
            const colors = ["#0d9488", "#10b981", "#f59e0b", "#0284c7", "#34d399"];
            return (
              <span
                key={i}
                className="confetti-piece"
                style={{
                  left: `${(i * 4.2 + (i % 3) * 1.5) % 98}%`,
                  background: colors[i % colors.length],
                  animationDelay: `${(i % 6) * 0.08}s`,
                  animationDuration: `${1.5 + (i % 4) * 0.2}s`,
                }}
              />
            );
          })}
        </div>
      )}

      {/* Toast Notification */}
      {toast && (
        <div
          role="status"
          style={{
            position: "fixed",
            bottom: 20,
            right: 20,
            zIndex: 80,
            padding: "12px 16px",
            borderRadius: 12,
            background: toast.type === "warning" ? "#b45309" : toast.type === "success" ? "#0f766e" : "#0f172a",
            color: "#ffffff",
            fontWeight: 700,
            fontSize: 14,
            boxShadow: "0 12px 28px rgba(0,0,0,0.25)",
            display: "flex",
            alignItems: "center",
            gap: 10,
          }}
        >
          {toast.type === "warning" ? <AlertTriangle size={18} /> : <CheckCircle2 size={18} />}
          <span>{toast.message}</span>
          {toast.action && (
            <button
              type="button"
              onClick={() => {
                const act = toast.action;
                setToast(null);
                act.onClick();
              }}
              style={{
                border: "1px solid rgba(255,255,255,0.45)",
                background: "rgba(255,255,255,0.16)",
                color: "#ffffff",
                borderRadius: 8,
                padding: "4px 10px",
                fontSize: 12.5,
                fontWeight: 800,
                cursor: "pointer",
                display: "inline-flex",
                alignItems: "center",
                gap: 4,
              }}
            >
              <FolderOpen size={13} />
              <span>{toast.action.label}</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}
