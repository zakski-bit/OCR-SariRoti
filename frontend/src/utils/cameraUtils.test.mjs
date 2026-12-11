import test from "node:test";
import assert from "node:assert/strict";

import {
  classifyCameraKind,
  formatCameraLabel,
  sortCamerasForScan,
  getNextToggleCamera,
  buildVideoConstraintsCandidates,
  DEFAULT_SCAN_ROIS,
  clampRoiBox,
  moveRoiBox,
  resizeRoiBox,
  toNormalizedScanRoisPayload,
} from "./cameraUtils.js";

test("classifyCameraKind identifies internal, external USB, and virtual cameras", () => {
  assert.equal(classifyCameraKind("Integrated Webcam (1bcf:28c0)"), "internal");
  assert.equal(classifyCameraKind("HD User Facing Built-in Camera"), "internal");
  assert.equal(classifyCameraKind("OBSBOT Meet SE StreamCamera (3564:fefe)"), "external");
  assert.equal(classifyCameraKind("RGB CAM (0bda:5187)"), "external");
  assert.equal(classifyCameraKind("USB2.0 PC CAMERA"), "external");
  assert.equal(classifyCameraKind("OBS Virtual Camera"), "virtual");
});

test("sortCamerasForScan orders external physical cameras before internal and virtual", () => {
  const input = [
    { deviceId: "cam-int", label: "Integrated Webcam (1bcf:28c0)" },
    { deviceId: "cam-virt", label: "OBS Virtual Camera" },
    { deviceId: "cam-ext", label: "OBSBOT Meet SE StreamCamera (3564:fefe)" },
  ];
  const sorted = sortCamerasForScan(input);
  assert.deepEqual(
    sorted.map((c) => c.deviceId),
    ["cam-ext", "cam-int", "cam-virt"]
  );
});

test("formatCameraLabel formats clear Indonesian Internal/Eksternal badges", () => {
  assert.equal(
    formatCameraLabel({ label: "Integrated Webcam (1bcf:28c0)" }, 0),
    "Internal • Integrated Webcam (1bcf:28c0)"
  );
  assert.equal(
    formatCameraLabel({ label: "OBSBOT Meet SE StreamCamera (3564:fefe)" }, 1),
    "Eksternal • OBSBOT Meet SE StreamCamera (3564:fefe)"
  );
  assert.equal(
    formatCameraLabel({ label: "" }, 0),
    "Kamera 1"
  );
});

test("getNextToggleCamera toggles cleanly between physical cameras before virtual", () => {
  const cams = [
    { deviceId: "cam-ext", label: "OBSBOT Meet SE StreamCamera (3564:fefe)" },
    { deviceId: "cam-int", label: "Integrated Webcam (1bcf:28c0)" },
    { deviceId: "cam-virt", label: "OBS Virtual Camera" },
  ];
  assert.equal(getNextToggleCamera(cams, "cam-ext")?.deviceId, "cam-int");
  assert.equal(getNextToggleCamera(cams, "cam-int")?.deviceId, "cam-ext");
});

test("buildVideoConstraintsCandidates falls back safely from exact resolution to native camera resolution", () => {
  const candidates = buildVideoConstraintsCandidates("cam-ext", { width: { ideal: 1920 }, height: { ideal: 1080 } });
  assert.equal(candidates.length, 2);
  assert.deepEqual(candidates[0], {
    deviceId: { exact: "cam-ext" },
    width: { ideal: 1920 },
    height: { ideal: 1080 },
  });
  assert.deepEqual(candidates[1], {
    deviceId: { exact: "cam-ext" },
  });
});

test("ROI helpers clamp, move, resize corners, and export normalized name_box & qty_box", () => {
  assert.ok(DEFAULT_SCAN_ROIS.nameBox && DEFAULT_SCAN_ROIS.qtyBox);
  const moved = moveRoiBox({ x: 0.85, y: 0.80, w: 0.25, h: 0.30 }, 0.2, 0.2);
  assert.ok(moved.x + moved.w <= 1.0001 && moved.y + moved.h <= 1.0001);
  assert.ok(moved.x >= 0 && moved.y >= 0);

  const shrunk = resizeRoiBox({ x: 0.2, y: 0.2, w: 0.1, h: 0.12 }, "nw", 0.2, 0.2);
  assert.ok(shrunk.w >= 0.06 && shrunk.h >= 0.10);

  const grown = resizeRoiBox({ x: 0.1, y: 0.1, w: 0.4, h: 0.5 }, "se", 0.12, 0.15);
  assert.ok(Math.abs(grown.w - 0.52) < 1e-6);
  assert.ok(Math.abs(grown.h - 0.65) < 1e-6);

  const payload = toNormalizedScanRoisPayload({
    nameBox: clampRoiBox({ x: 0.1, y: 0.15, w: 0.4, h: 0.7 }),
    qtyBox: clampRoiBox({ x: 0.55, y: 0.15, w: 0.15, h: 0.7 }),
  });
  assert.deepEqual(payload, {
    name_box: { ymin: 0.15, xmin: 0.1, ymax: 0.85, xmax: 0.5 },
    qty_box: { ymin: 0.15, xmin: 0.55, ymax: 0.85, xmax: 0.7 },
  });
});
