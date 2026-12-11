/**
 * Helper utilities for classifying, sorting, labeling, and switching
 * between local Internal (laptop) and External (USB/OBSBOT) cameras.
 */

const VIRTUAL_CAM_RE = /obs\s*virtual|virtual\s*cam|snap\s*cam|manycam|iriun|droidcam\s*source|ndi\s*webcam|chromacam/i;
const INTERNAL_CAM_RE = /integrated|internal|built-?in|facetime|user\s*facing|hp\s*truevision|easycamera|front\s*cam|1bcf:28c0/i;
const EXTERNAL_CAM_RE = /rgb|obsbot|logitech|brio|c920|c922|elgato|razer|usb|external|back|rear|environment|streamcam|ruishi|0bda:|3564:/i;

/**
 * Classify a MediaDeviceInfo label into `"external"`, `"internal"`, or `"virtual"`.
 */
export function classifyCameraKind(label = "") {
  const txt = String(label || "").trim();
  if (!txt) return "external";
  if (VIRTUAL_CAM_RE.test(txt)) return "virtual";
  if (INTERNAL_CAM_RE.test(txt)) return "internal";
  if (EXTERNAL_CAM_RE.test(txt)) return "external";
  return "external";
}

/**
 * Order video input devices cleanly: External USB cameras first, Internal second, Virtual last.
 */
export function sortCamerasForScan(cams = []) {
  const priority = { external: 0, internal: 1, virtual: 2 };
  return [...cams].sort((a, b) => {
    const pa = priority[classifyCameraKind(a?.label)] ?? 0;
    const pb = priority[classifyCameraKind(b?.label)] ?? 0;
    return pa - pb;
  });
}

/**
 * Build a clear Indonesian label showing Internal vs Eksternal vs Virtual prefix.
 */
export function formatCameraLabel(cam, index = 0) {
  const raw = String(cam?.label || "").trim();
  if (!raw) return `Kamera ${index + 1}`;
  const kind = classifyCameraKind(raw);
  const tag = kind === "internal" ? "Internal" : kind === "virtual" ? "Virtual" : "Eksternal";
  return `${tag} • ${raw}`;
}

/**
 * Return the next camera to switch to, preferring real physical cameras before virtual ones.
 */
export function getNextToggleCamera(cams = [], currentDeviceId = "") {
  if (!Array.isArray(cams) || cams.length < 2) return null;
  const physical = cams.filter((c) => classifyCameraKind(c?.label) !== "virtual");
  const pool = physical.length >= 2 ? physical : cams;
  const curIdx = pool.findIndex((c) => c.deviceId === currentDeviceId);
  const nextIdx = curIdx >= 0 ? (curIdx + 1) % pool.length : 0;
  return pool[nextIdx] || null;
}

/**
 * Build progressive getUserMedia video constraint fallbacks so switching between
 * cameras with different supported resolutions (e.g. 1080p USB vs 720p laptop) succeeds.
 */
export function buildVideoConstraintsCandidates(deviceId, resDims = {}) {
  if (deviceId) {
    return [
      { deviceId: { exact: deviceId }, ...resDims },
      { deviceId: { exact: deviceId } },
    ];
  }
  return [
    { ...resDims },
    {},
  ];
}

export const DEFAULT_SCAN_ROIS = {
  nameBox: { x: 0.12, y: 0.12, w: 0.43, h: 0.76 },
  qtyBox: { x: 0.58, y: 0.12, w: 0.18, h: 0.76 },
};

const MIN_ROI_W = 0.06;
const MIN_ROI_H = 0.10;

export function clampRoiBox(box = {}) {
  const w = Math.max(MIN_ROI_W, Math.min(0.85, Number(box.w) || 0.2));
  const h = Math.max(MIN_ROI_H, Math.min(0.96, Number(box.h) || 0.5));
  const x = Math.max(0, Math.min(1 - w, Number(box.x) || 0));
  const y = Math.max(0, Math.min(1 - h, Number(box.y) || 0));
  return {
    x: Number(x.toFixed(4)),
    y: Number(y.toFixed(4)),
    w: Number(w.toFixed(4)),
    h: Number(h.toFixed(4)),
  };
}

export function moveRoiBox(box, dxNorm, dyNorm) {
  const safe = clampRoiBox(box);
  return clampRoiBox({
    ...safe,
    x: safe.x + Number(dxNorm || 0),
    y: safe.y + Number(dyNorm || 0),
  });
}

export function resizeRoiBox(box, handle, dxNorm, dyNorm) {
  const safe = clampRoiBox(box);
  let x1 = safe.x;
  let y1 = safe.y;
  let x2 = safe.x + safe.w;
  let y2 = safe.y + safe.h;
  const dx = Number(dxNorm || 0);
  const dy = Number(dyNorm || 0);

  if (handle.includes("w")) {
    x1 = Math.max(0, Math.min(x2 - MIN_ROI_W, x1 + dx));
  }
  if (handle.includes("e")) {
    x2 = Math.min(1, Math.max(x1 + MIN_ROI_W, x2 + dx));
  }
  if (handle.includes("n")) {
    y1 = Math.max(0, Math.min(y2 - MIN_ROI_H, y1 + dy));
  }
  if (handle.includes("s")) {
    y2 = Math.min(1, Math.max(y1 + MIN_ROI_H, y2 + dy));
  }
  return clampRoiBox({ x: x1, y: y1, w: x2 - x1, h: y2 - y1 });
}

export function toNormalizedScanRoisPayload(rois) {
  const nameBox = clampRoiBox(rois?.nameBox || DEFAULT_SCAN_ROIS.nameBox);
  const qtyBox = clampRoiBox(rois?.qtyBox || DEFAULT_SCAN_ROIS.qtyBox);
  return {
    name_box: {
      ymin: nameBox.y,
      xmin: nameBox.x,
      ymax: Number((nameBox.y + nameBox.h).toFixed(4)),
      xmax: Number((nameBox.x + nameBox.w).toFixed(4)),
    },
    qty_box: {
      ymin: qtyBox.y,
      xmin: qtyBox.x,
      ymax: Number((qtyBox.y + qtyBox.h).toFixed(4)),
      xmax: Number((qtyBox.x + qtyBox.w).toFixed(4)),
    },
  };
}
