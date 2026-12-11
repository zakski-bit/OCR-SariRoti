import React, { useCallback, useEffect, useRef, useState } from "react";
import { ZoomIn, ZoomOut, Maximize2, RotateCw } from "lucide-react";

/**
 * Interactive Scan Viewer for Form 4T:
 * - Auto-orients landscape scans to A4 vertical (portrait) on load
 * - Minimum zoom strictly clamped at 100% (1.0x .. 3.5x)
 * - Pan clamped so the paper never disappears off-screen
 */
export default function ScanViewer({ imageUrl, onSwitchUploadTab }) {
  const [zoom, setZoom] = useState(1);
  const [rotation, setRotation] = useState(0);
  const [autoRot, setAutoRot] = useState(0);
  const [pan, setPan] = useState({ x: 0, y: 0 });

  const dragging = useRef(false);
  const lastPt = useRef({ x: 0, y: 0 });
  const pointers = useRef(new Map());
  const lastPinchDist = useRef(null);
  const stageRef = useRef(null);
  const imgRef = useRef(null);

  const clampZoom = (z) => Math.max(1, Math.min(3.5, Number(z.toFixed(2))));

  const clampPan = useCallback(
    (nextPan, targetZoom, targetRot = rotation) => {
      if (targetZoom <= 1.01) return { x: 0, y: 0 };
      const stage = stageRef.current;
      const img = imgRef.current;
      if (!stage || !img) return { x: 0, y: 0 };

      const isQuarter = targetRot % 180 !== 0;
      const effW = isQuarter ? img.clientHeight : img.clientWidth;
      const effH = isQuarter ? img.clientWidth : img.clientHeight;
      const maxX = Math.max(0, (effW * targetZoom - stage.clientWidth) / 2 + 24);
      const maxY = Math.max(0, (effH * targetZoom - stage.clientHeight) / 2 + 24);

      return {
        x: Math.max(-maxX, Math.min(maxX, nextPan.x)),
        y: Math.max(-maxY, Math.min(maxY, nextPan.y)),
      };
    },
    [rotation]
  );

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setRotation(0);
    setAutoRot(0);
  }, [imageUrl]);

  useEffect(() => {
    setPan((prev) => clampPan(prev, zoom, rotation));
  }, [zoom, rotation, clampPan]);

  // Attach non-passive wheel listener so e.preventDefault() never triggers browser passive warning
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return undefined;
    const onWheelNative = (e) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.16 : -0.16;
      setZoom((z) => clampZoom(z + delta));
    };
    el.addEventListener("wheel", onWheelNative, { passive: false });
    return () => el.removeEventListener("wheel", onWheelNative);
  }, []);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setRotation(autoRot);
  };

  const handleImageLoad = (e) => {
    // No auto-rotate: the backend already deskews and orients the scan from the
    // text direction itself. Rotating landscape previews here misaligns wide
    // receipts (the row crops no longer line up with the drawn ROI boxes).
    setAutoRot(0);
    setRotation(0);
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const onPointerDown = (e) => {
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.current.size === 1 && zoom > 1) {
      dragging.current = true;
      lastPt.current = { x: e.clientX, y: e.clientY };
    }
  };

  const onPointerMove = (e) => {
    if (pointers.current.has(e.pointerId)) {
      pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }
    if (pointers.current.size === 2) {
      const pts = Array.from(pointers.current.values());
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      if (lastPinchDist.current) {
        const scaleDelta = (dist - lastPinchDist.current) * 0.005;
        setZoom((z) => clampZoom(z + scaleDelta));
      }
      lastPinchDist.current = dist;
      return;
    }
    if (!dragging.current || zoom <= 1) return;
    const dx = e.clientX - lastPt.current.x;
    const dy = e.clientY - lastPt.current.y;
    lastPt.current = { x: e.clientX, y: e.clientY };
    setPan((p) => clampPan({ x: p.x + dx, y: p.y + dy }, zoom, rotation));
  };

  const onPointerUp = (e) => {
    pointers.current.delete(e.pointerId);
    if (pointers.current.size < 2) lastPinchDist.current = null;
    if (pointers.current.size === 0) dragging.current = false;
  };

  return (
    <div className="panel-card">
      <div className="panel-head">
        <span style={{ fontWeight: 800, fontSize: 13 }}>DOKUMEN SCAN 4T</span>
      </div>

      <div
        ref={stageRef}
        className="canvas-stage"
        style={{ cursor: zoom > 1 ? "grab" : "default" }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      >
        {imageUrl ? (
          <div
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transition: dragging.current ? "none" : "transform 100ms ease-out",
              position: "relative",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              maxWidth: "92%",
              maxHeight: "92%",
            }}
          >
            <img
              ref={imgRef}
              src={imageUrl}
              alt="Scan Dokumen Form 4T"
              className="scan-photo-reveal"
              draggable={false}
              onLoad={handleImageLoad}
              style={{
                display: "block",
                maxHeight: autoRot !== 0 ? "48vh" : "68vh",
                maxWidth: "100%",
                width: "auto",
                height: "auto",
                transform: `rotate(${rotation}deg)`,
                transition: dragging.current ? "none" : "transform 120ms ease-out",
                borderRadius: 4,
              }}
            />
          </div>
        ) : (
          <div style={{ textAlign: "center", color: "#cbd5e1", padding: 24, display: "flex", flexDirection: "column", alignItems: "center", gap: 10 }}>
            <svg className="anim-float" width="60" height="66" viewBox="0 0 60 66" fill="none" aria-hidden="true">
              <rect x="10" y="6" width="40" height="54" rx="5" fill="#0f172a" stroke="#475569" strokeWidth="2" />
              <path d="M18 18h24M18 26h24M18 34h16" stroke="#64748b" strokeWidth="2.2" strokeLinecap="round" />
              <path className="anim-laser" d="M12 32h36" stroke="#10b981" strokeWidth="2.5" strokeLinecap="round" />
            </svg>
            <p style={{ margin: 0, fontWeight: 700 }}>Belum ada gambar dimuat</p>
            <button type="button" className="btn btn-primary" onClick={onSwitchUploadTab}>
              Unggah Foto Form 4T
            </button>
          </div>
        )}
      </div>

      <div className="canvas-toolbar">
        <button
          type="button"
          className="tool-btn"
          disabled={zoom <= 1}
          onClick={() => setZoom((z) => clampZoom(z - 0.25))}
        >
          <ZoomOut size={15} />
          <span>Zoom Out</span>
        </button>
        <button
          type="button"
          className="tool-btn"
          disabled={zoom >= 3.5}
          onClick={() => setZoom((z) => clampZoom(z + 0.25))}
        >
          <ZoomIn size={15} />
          <span>Zoom In</span>
        </button>
        <button type="button" className="tool-btn" onClick={resetView}>
          <Maximize2 size={15} />
          <span>Fit</span>
        </button>
        <button type="button" className="tool-btn" onClick={() => setRotation((r) => (r + 90) % 360)}>
          <RotateCw size={15} />
          <span>Putar 90°</span>
        </button>
      </div>
    </div>
  );
}
