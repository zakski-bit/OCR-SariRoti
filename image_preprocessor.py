"""
OpenCV Image Preprocessor for Dot-Matrix Receipts (Form 4T).
Handles:
1. Capture Quality Gate (resolution, sharpness, glare, uneven lighting checks).
2. Auto-Orientation (upright orientation check).
3. Safe 4-Point Document Contour Detection & Perspective Warp.
4. Illumination Flattening (Background Division to remove shadows & paper folds).
5. Horizontal Projection Profile Deskew (immune to black carbon patches & dark borders).
6. Pre-Stage-1 Dot-Matrix Pin-Bridging Enhancement.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional, List


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Orders 4 coordinates in clockwise order:
    [top-left, top-right, bottom-right, bottom-left].
    """
    pts = np.asarray(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform_with_matrix(image: np.ndarray, pts: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Applies 4-point perspective warp to extract a flat rectangular document
    and returns both the warped image and the 3x3 perspective transform matrix.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    max_width = max(int(width_a), int(width_b))

    height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    max_height = max(int(height_a), int(height_b))

    if max_width <= 10 or max_height <= 10:
        return image, None

    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype="float32")

    m = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, m, (max_width, max_height))
    return warped, m


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Applies 4-point perspective warp to extract a flat rectangular document.
    """
    warped, _ = four_point_transform_with_matrix(image, pts)
    return warped


def assess_image_quality(image: np.ndarray) -> Dict[str, Any]:
    """
    Priority 1 Capture Quality Gate for Form 4T scans (Kiosk C50H & Mobile).
    Evaluates resolution/pixel budget, sharpness (Laplacian variance),
    glare/overexposure, and illumination unevenness.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    # Central 80% ROI avoids dark table borders skewing metrics
    y1, y2 = int(h * 0.10), int(h * 0.90)
    x1, x2 = int(w * 0.10), int(w * 0.90)
    roi = gray[y1:y2, x1:x2] if (y2 > y1 + 10 and x2 > x1 + 10) else gray

    # Normalize to 1000px height before Laplacian so sharpness threshold is resolution-invariant
    scale = 1000.0 / float(max(roi.shape[0], 1))
    roi_norm = cv2.resize(
        roi,
        (max(1, int(roi.shape[1] * scale)), 1000),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )
    lap_var = float(cv2.Laplacian(roi_norm, cv2.CV_64F).var())
    glare_ratio = float(np.mean(roi >= 248))

    # Background illumination spread (uneven flashlight / shadow gradient)
    bg_blur = cv2.GaussianBlur(roi_norm, (51, 51), 0)
    bg_spread = float(np.percentile(bg_blur, 92) - np.percentile(bg_blur, 8))

    # Effective upright height for 35-37 row Form 4T
    upright_h = max(h, w)
    est_row_px = round((upright_h * 0.56) / 36.0, 1)

    warnings: List[str] = []
    score = 100

    if upright_h < 1100:
        warnings.append(
            f"Resolusi foto rendah ({w}x{h}px, estimasi tinggi baris ~{est_row_px}px). "
            "Disarankan minimal 1280px–1920px agar titik dot-matrix terbaca tajam."
        )
        score -= 30
    elif upright_h < 1400:
        score -= 10

    if lap_var < 55.0:
        warnings.append(
            f"Foto agak buram (ketajaman={lap_var:.0f}). Pastikan kamera fokus dan kertas tidak bergerak."
        )
        score -= 25

    if glare_ratio > 0.18:
        warnings.append(
            f"Terdeteksi pantulan cahaya/silau berlebih ({glare_ratio:.0%}). Kurangi sudut lampu senter."
        )
        score -= 20

    if bg_spread > 55.0:
        warnings.append(
            f"Pencahayaan tidak merata/bayangan kuat (spread={bg_spread:.0f}); illumination flattening diterapkan."
        )
        score -= 10

    score = max(0, min(100, score))
    return {
        "width": int(w),
        "height": int(h),
        "estimated_row_height_px": est_row_px,
        "sharpness_laplacian": round(lap_var, 1),
        "glare_ratio": round(glare_ratio, 4),
        "illumination_spread": round(bg_spread, 1),
        "quality_score": score,
        "passed": score >= 60 and upright_h >= 850 and lap_var >= 35.0,
        "warnings": warnings,
    }


def flatten_illumination(image: np.ndarray, kernel_size: Optional[int] = None) -> np.ndarray:
    """
    Priority 2 Background Division (Illumination Flattening).
    Estimates local paper illumination using a large elliptical morphological closing
    + Gaussian smoothing, then divides `gray / background * 255`.
    Removes overhead light gradients, shadows, and horizontal paper fold creases
    without amplifying blank-paper sensor noise.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    h, w = gray.shape[:2]

    if kernel_size is None:
        k = max(25, min(61, int(min(h, w) // 22) | 1))
    else:
        k = max(15, int(kernel_size) | 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    bg = np.maximum(bg, 16)  # prevent division blow-up on black borders/carbon patches

    flat = cv2.divide(gray, bg, scale=255)

    # Gentle percentile stretch on paper foreground while preserving dot-matrix ink
    p1 = float(np.percentile(flat, 1.0))
    p98 = float(np.percentile(flat, 98.0))
    if p98 - p1 >= 25.0:
        flat_f = (flat.astype(np.float32) - p1) * (255.0 / (p98 - p1))
        flat = np.clip(flat_f, 0, 255).astype(np.uint8)

    if image.ndim == 3:
        return cv2.cvtColor(flat, cv2.COLOR_GRAY2BGR)
    return flat


def enhance_dotmatrix_for_stage1(image: np.ndarray, pre_flat: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Priority 2 Pre-Stage-1 Dot-Matrix Restoration.
    Combines Background Division + mild elliptical ink closing (pin-bridging)
    + gentle CLAHE so DBNet/SVTR detect faint Epson 9-pin lines accurately.
    """
    flat_bgr = pre_flat if pre_flat is not None else flatten_illumination(image)
    flat_gray = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2GRAY)

    # Light pin-bridging on dark ink (size 2x2 or 3x3 depending on resolution)
    h = flat_gray.shape[0]
    k_pin = (3, 3) if h >= 1200 else (2, 2)
    inv = 255 - flat_gray
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, k_pin)
    closed_inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel)
    closed_gray = 255 - closed_inv

    # Blend 55% pin-bridged + 45% flattened so inner loops of 0/6/8/9 stay crisp
    blended = cv2.addWeighted(closed_gray, 0.55, flat_gray, 0.45, 0)

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    enhanced = clahe.apply(blended)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def camscanner_bw_scan(image: np.ndarray, pre_flat: Optional[np.ndarray] = None) -> np.ndarray:
    """
    CamScanner-style High-Contrast Monochrome (Hitam-Putih) Document Scan.
    Accepts optional `pre_flat` to avoid running Background Division twice.
    """
    was_color = image.ndim == 3
    flat = pre_flat if pre_flat is not None else flatten_illumination(image)
    flat_gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY) if flat.ndim == 3 else flat

    h, w = flat_gray.shape[:2]
    # Local adaptive paper floor estimation (large window captures paper reflectance without erasing ink)
    k = max(25, min(65, int(min(h, w) // 24) | 1))
    local_mean = cv2.GaussianBlur(flat_gray.astype(np.float32), (k, k), 0)

    # Background noise slightly below local mean maps cleanly to pure white (255)
    white_floor = np.clip(local_mean - 8.0, 115.0, 244.0)
    darkness = np.clip((white_floor - flat_gray.astype(np.float32)) / 118.0, 0.0, 1.0)
    # Suppress tiny paper grain (< 5% normalized darkness) and sharpen real ink curve
    darkness = np.where(darkness < 0.045, 0.0, darkness)
    ink_curve = np.power(darkness, 0.66)

    bw_f = 255.0 * (1.0 - ink_curve)
    bw_u8 = np.clip(bw_f, 0, 255).astype(np.uint8)

    # Mild unsharp contrast boost for faint 9-pin strokes while clamping background at 255
    blur = cv2.GaussianBlur(bw_u8, (0, 0), 1.0)
    sharp_bw = cv2.addWeighted(bw_u8, 1.15, blur, -0.15, 0)
    sharp_bw[bw_u8 >= 248] = 255

    if was_color:
        return cv2.cvtColor(sharp_bw, cv2.COLOR_GRAY2BGR)
    return sharp_bw


def detect_document_contour(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Detects the 4 corners of a receipt or sheet of paper in the image.
    Returns 4x2 points array or None if not found or already tightly cropped.
    """
    h, w = image.shape[:2]
    img_area = float(h * w)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 200)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(edged, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        area = cv2.contourArea(approx)

        # Require a true outer paper quadrilateral covering 45%..96% of the frame
        # (avoids locking onto an inner table box or black carbon patch)
        if len(approx) == 4 and (img_area * 0.45) < area < (img_area * 0.96):
            return approx.reshape(4, 2)

    return None


def calculate_text_skew_angle(image: np.ndarray, max_angle: float = 45.0) -> float:
    """
    Wide-Range Horizontal Projection Profile Deskew ([-45°, +45°]).
    Flattens illumination, inspects a centered circular disk inside the central ROI
    (eliminating dark borders, carbon patches, and square-corner rotation bias),
    and sweeps coarse-to-fine angles so camera tilts straighten accurately.
    """
    flat_bgr = flatten_illumination(image)
    gray = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2GRAY) if flat_bgr.ndim == 3 else flat_bgr
    h, w = gray.shape[:2]
    if h < 40 or w < 40:
        return 0.0

    # Central ROI excludes dark desk edges, stickers, and corner carbon patches
    roi = gray[int(h * 0.10):int(h * 0.90), int(w * 0.08):int(w * 0.92)]
    if roi.size < 400:
        roi = gray

    # Downscale to ~500px height for fast projection sweep (~30ms on CPU)
    rh, rw = roi.shape[:2]
    scale = min(1.0, 360.0 / float(max(rh, 1)))
    if scale < 1.0:
        small = cv2.resize(roi, (max(1, int(rw * scale)), max(1, int(rh * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = roi

    # Adaptive binary text mask (dark ink -> 255)
    bin_inv = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 10
    )

    # Remove huge solid dark blobs (e.g. black carbon tear strip) so they don't dominate projection
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_inv, connectivity=8)
    max_blob_area = small.shape[0] * small.shape[1] * 0.015
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] > max_blob_area:
            bin_inv[labels == lbl] = 0

    # Centered circular disk mask keeps active pixel budget identical across all angles
    sh, sw = bin_inv.shape[:2]
    cy, cx = sh * 0.5, sw * 0.5
    radius = 0.45 * min(sh, sw)
    yy, xx = np.ogrid[:sh, :sw]
    bin_inv[(((yy - cy) ** 2 + (xx - cx) ** 2) > (radius ** 2))] = 0

    if int(np.count_nonzero(bin_inv)) < 80:
        return 0.0

    center = (cx, cy)

    def _proj_score(ang: float) -> float:
        M = cv2.getRotationMatrix2D(center, ang, 1.0)
        rot = cv2.warpAffine(bin_inv, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = np.sum(rot > 0, axis=1, dtype=np.float32)
        return float(np.var(row_sums))

    max_ang = max(5.0, float(max_angle))
    # Stage 1: Fast coarse sweep [-max_ang, +max_ang] in 2.0° steps
    coarse_angles = np.arange(-max_ang, max_ang + 0.01, 2.0)
    zero_score = _proj_score(0.0)
    best_angle = 0.0
    best_score = zero_score
    for ang in coarse_angles:
        sc = _proj_score(float(ang))
        if sc > best_score:
            best_score = sc
            best_angle = float(ang)

    # Stage 2: Medium sweep around best coarse angle in 0.4° increments
    med_angles = np.arange(max(-max_ang, best_angle - 2.0), min(max_ang, best_angle + 2.0) + 0.01, 0.4)
    for ang in med_angles:
        sc = _proj_score(float(ang))
        if sc > best_score:
            best_score = sc
            best_angle = float(ang)

    # Stage 3: Fine sub-degree sweep in 0.1° increments
    fine_angles = np.arange(max(-max_ang, best_angle - 0.4), min(max_ang, best_angle + 0.4) + 0.01, 0.1)
    for ang in fine_angles:
        sc = _proj_score(float(ang))
        if sc > best_score:
            best_score = sc
            best_angle = float(ang)

    min_gain = 1.035 if abs(best_angle) > 8.0 else 1.02
    if zero_score > 0 and (best_score / zero_score) < min_gain:
        return 0.0

    return round(float(best_angle), 2)


def _rotate_image_safe_with_matrix(image: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rotate image cleanly using bright median paper background border fill,
    returning `(rotated_image, affine_matrix)`. Expands canvas when abs(angle_deg) > 2.5°.
    """
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cy1, cy2 = int(h * 0.20), int(h * 0.80)
    cx1, cx2 = int(w * 0.20), int(w * 0.80)
    sample = image[cy1:cy2, cx1:cx2] if (cy2 > cy1 + 4 and cx2 > cx1 + 4) else image
    if image.ndim == 3:
        fill_val = tuple(int(np.percentile(sample[:, :, c], 75)) for c in range(3))
    else:
        fill_val = int(np.percentile(sample, 75))

    if abs(angle_deg) > 2.5:
        cos_v = abs(float(rot_mat[0, 0]))
        sin_v = abs(float(rot_mat[0, 1]))
        out_w = int(round((h * sin_v) + (w * cos_v)))
        out_h = int(round((h * cos_v) + (w * sin_v)))
        rot_mat[0, 2] += (out_w / 2.0) - center[0]
        rot_mat[1, 2] += (out_h / 2.0) - center[1]
    else:
        out_w, out_h = w, h

    rotated = cv2.warpAffine(
        image,
        rot_mat,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_val,
    )
    return rotated, rot_mat


def _rotate_image_safe(image: np.ndarray, angle_deg: float) -> np.ndarray:
    rotated, _ = _rotate_image_safe_with_matrix(image, angle_deg)
    return rotated


def _init_roi_polygons(scan_rois: Optional[Dict[str, Any]], h: int, w: int) -> Dict[str, np.ndarray]:
    if not isinstance(scan_rois, dict):
        return {}
    polys: Dict[str, np.ndarray] = {}
    for key in ("name_box", "qty_box"):
        box = scan_rois.get(key)
        if not isinstance(box, dict):
            continue
        try:
            y1 = max(0.0, min(1.0, float(box["ymin"]))) * h
            x1 = max(0.0, min(1.0, float(box["xmin"]))) * w
            y2 = max(0.0, min(1.0, float(box["ymax"]))) * h
            x2 = max(0.0, min(1.0, float(box["xmax"]))) * w
        except (KeyError, TypeError, ValueError):
            continue
        if x2 > x1 + 4 and y2 > y1 + 4:
            polys[key] = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return polys


def _poly_to_midpoint_rect(pts: np.ndarray, h: int, w: int) -> Optional[List[int]]:
    """
    Convert a transformed 4-corner polygon `[tl, tr, br, bl]` into an axis-aligned
    `[ymin, xmin, ymax, xmax]` using opposite-edge midpoints so tall tilted boxes
    do not bloat horizontally into adjacent columns by `height * sin(theta)`.
    """
    m01 = (pts[0] + pts[1]) * 0.5
    m23 = (pts[2] + pts[3]) * 0.5
    m12 = (pts[1] + pts[2]) * 0.5
    m30 = (pts[3] + pts[0]) * 0.5

    if abs(float(m12[0] - m30[0])) >= abs(float(m23[0] - m01[0])):
        x1_f, x2_f = min(float(m12[0]), float(m30[0])), max(float(m12[0]), float(m30[0]))
        y1_f, y2_f = min(float(m01[1]), float(m23[1])), max(float(m01[1]), float(m23[1]))
    else:
        x1_f, x2_f = min(float(m01[0]), float(m23[0])), max(float(m01[0]), float(m23[0]))
        y1_f, y2_f = min(float(m12[1]), float(m30[1])), max(float(m12[1]), float(m30[1]))

    ry1 = max(0, min(h, int(round(y1_f))))
    rx1 = max(0, min(w, int(round(x1_f))))
    ry2 = max(0, min(h, int(round(y2_f))))
    rx2 = max(0, min(w, int(round(x2_f))))
    if rx2 > rx1 + 4 and ry2 > ry1 + 4:
        return [ry1, rx1, ry2, rx2]
    return None


def transform_roi_bboxes_quarter(rois_px: Optional[Dict[str, List[int]]], h_old: int, w_old: int, rot_flag: int) -> Optional[Dict[str, List[int]]]:
    """Rotate pixel ROI boxes `[ymin, xmin, ymax, xmax]` through cv2 90/180/270 flags."""
    if not rois_px:
        return rois_px
    out: Dict[str, List[int]] = {}
    for key, b in rois_px.items():
        y1, x1, y2, x2 = [float(v) for v in b]
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        if rot_flag == cv2.ROTATE_90_CLOCKWISE:
            new_pts = np.column_stack([h_old - 1.0 - pts[:, 1], pts[:, 0]])
            nh, nw = w_old, h_old
        elif rot_flag == cv2.ROTATE_180:
            new_pts = np.column_stack([w_old - 1.0 - pts[:, 0], h_old - 1.0 - pts[:, 1]])
            nh, nw = h_old, w_old
        elif rot_flag == cv2.ROTATE_90_COUNTERCLOCKWISE:
            new_pts = np.column_stack([pts[:, 1], w_old - 1.0 - pts[:, 0]])
            nh, nw = w_old, h_old
        else:
            new_pts = pts
            nh, nw = h_old, w_old
        ry1 = max(0, min(nh, int(round(float(np.min(new_pts[:, 1]))))))
        rx1 = max(0, min(nw, int(round(float(np.min(new_pts[:, 0]))))))
        ry2 = max(0, min(nh, int(round(float(np.max(new_pts[:, 1]))))))
        rx2 = max(0, min(nw, int(round(float(np.max(new_pts[:, 0]))))))
        if rx2 > rx1 + 4 and ry2 > ry1 + 4:
            out[key] = [ry1, rx1, ry2, rx2]
    return out


def detect_best_text_orientation(image: np.ndarray) -> Tuple[Optional[int], float, List[Tuple[float, float]]]:
    """
    Detect best upright orientation (0, 90 CW, 180, 90 CCW) using horizontal
    text-line density instead of Form 4T keywords. Works for any document
    (handwritten lists, printed tables, dot-matrix receipts).
    Returns (cv2_rotate_flag, confidence_score, angle_scores).
    """
    # A portrait page never needs a quarter turn to become upright: it would turn
    # the form landscape. Without this restriction a portrait form tilted 10°
    # scores higher on the 90° axis (its table columns form peaks too) and gets
    # flipped, swapping name/qty ROIs. ponytail: a dense form photographed
    # sideways is not auto-righted — the viewer's "Putar 90°" button covers it.
    flags = [None, cv2.ROTATE_180] if image.shape[0] >= image.shape[1] else [
        None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE
    ]
    scores: List[Tuple[float, float]] = []  # (angle_deg, score)
    best_flag = None
    best_score = -1.0

    for flag in flags:
        cand = image if flag is None else cv2.rotate(image, flag)
        gray = cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY) if cand.ndim == 3 else cand

        # Downscale for speed
        h, w = gray.shape[:2]
        scale = min(1.0, 700.0 / float(max(h, w)))
        if scale < 1.0:
            small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            small = gray

        # Binarize dark ink -> 255
        bin_inv = cv2.adaptiveThreshold(
            small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15
        )
        # Remove huge solid blobs (carbon patches, borders)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_inv, connectivity=8)
        max_blob = small.shape[0] * small.shape[1] * 0.02
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] > max_blob:
                bin_inv[labels == lbl] = 0

        # Horizontal projection profile: text lines create peaks
        row_sums = np.sum(bin_inv > 0, axis=1, dtype=np.float32)
        if row_sums.size == 0 or row_sums.max() == 0:
            scores.append((0.0 if flag is None else {None: 0.0, cv2.ROTATE_90_CLOCKWISE: 90.0, cv2.ROTATE_180: 180.0, cv2.ROTATE_90_COUNTERCLOCKWISE: 270.0}[flag], 0.0))
            continue

        # Score = variance of row sums (peaks = text lines) normalized by mean
        mean_val = float(np.mean(row_sums))
        var_val = float(np.var(row_sums))
        score = var_val / (mean_val + 1.0) if mean_val > 0 else 0.0

        angle_deg = {None: 0.0, cv2.ROTATE_90_CLOCKWISE: 90.0, cv2.ROTATE_180: 180.0, cv2.ROTATE_90_COUNTERCLOCKWISE: 270.0}[flag]
        scores.append((angle_deg, score))

        if score > best_score:
            best_score = score
            best_flag = flag

    return best_flag, round(best_score, 4), scores


def auto_deskew_and_straighten(
    image: np.ndarray,
    scan_rois: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Complete Pre-processing Pipeline:
    1. Assess capture quality (resolution, sharpness, glare, lighting).
    2. Upright auto-rotation if landscape.
    3. Safe 4-point perspective warp if clear outer paper contour detected.
    4. Horizontal projection profile deskew rectification.
    Optionally tracks normalized `scan_rois` (`name_box`, `qty_box`) into final coordinates.
    Returns (rectified_image, meta_info).
    """
    quality = assess_image_quality(image)
    h, w = image.shape[:2]
    transformed = False
    applied_rotation = 0.0
    roi_polys = _init_roi_polygons(scan_rois, h, w)

    # 1. Orientation is decided by the text itself (step 1b), never by the page
    # shape: a naturally landscape sheet (wide handwritten table, dot-matrix
    # receipt) would otherwise be rotated into portrait and its text turned
    # vertical. Step 1b tries all four quarter turns for landscape inputs.

    # 1b. Orientation from the text itself, never from the page shape.
    # Dense documents score nearly equal on both axes (measured 0.98-1.10 on real
    # Form 4T scans, 2.1-3.9 on loose handwriting), so a low ratio gate plus an
    # absolute floor keeps a legitimately landscape page upright while still
    # righting a genuinely sideways scan.
    best_flag, best_orient_score, orient_scores = detect_best_text_orientation(image)
    upright_score = next((s for ang, s in orient_scores if ang == 0.0), 0.0)
    if best_flag is not None and best_orient_score > max(upright_score * 1.25, 0.05):
        h_prev, w_prev = h, w
        if best_flag == cv2.ROTATE_90_CLOCKWISE:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            h, w = w_prev, h_prev
            for k, pts in list(roi_polys.items()):
                roi_polys[k] = np.column_stack([h_prev - 1.0 - pts[:, 1], pts[:, 0]]).astype(np.float32)
        elif best_flag == cv2.ROTATE_180:
            image = cv2.rotate(image, cv2.ROTATE_180)
            h, w = h_prev, w_prev
            for k, pts in list(roi_polys.items()):
                roi_polys[k] = np.column_stack([w_prev - 1.0 - pts[:, 0], h_prev - 1.0 - pts[:, 1]]).astype(np.float32)
        elif best_flag == cv2.ROTATE_90_COUNTERCLOCKWISE:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            h, w = w_prev, h_prev
            for k, pts in list(roi_polys.items()):
                roi_polys[k] = np.column_stack([pts[:, 1], w_prev - 1.0 - pts[:, 0]]).astype(np.float32)
        transformed = True

    # 2. Safe 4-Point Perspective Warp
    corners = detect_document_contour(image)
    if corners is not None:
        warped, persp_m = four_point_transform_with_matrix(image, corners)
        wh, ww = warped.shape[:2]
        if ww > 250 and wh > 250 and (wh / max(ww, 1)) > 0.85 and (wh * ww) > (h * w * 0.45):
            image = warped
            h, w = image.shape[:2]
            if persp_m is not None:
                for k, pts in list(roi_polys.items()):
                    roi_polys[k] = cv2.perspectiveTransform(pts.reshape(1, -1, 2), persp_m).reshape(-1, 2)
            transformed = True
        else:
            corners = None

    # 3. Wide-range text skew angle via Horizontal Projection Profile ([-25°, +25°])
    skew_angle = calculate_text_skew_angle(image)
    if abs(skew_angle) > 0.35:
        image, rot_mat = _rotate_image_safe_with_matrix(image, skew_angle)
        h, w = image.shape[:2]
        for k, pts in list(roi_polys.items()):
            roi_polys[k] = cv2.transform(pts.reshape(1, -1, 2), rot_mat).reshape(-1, 2)
        applied_rotation = skew_angle
        transformed = True

    transformed_rois: Optional[Dict[str, List[int]]] = None
    if roi_polys:
        transformed_rois = {}
        for k, pts in roi_polys.items():
            rect_b = _poly_to_midpoint_rect(pts, h, w)
            if rect_b is not None:
                transformed_rois[k] = rect_b

    meta = {
        "transformed": transformed,
        "angle": round(applied_rotation, 2),
        "final_width": w,
        "final_height": h,
        "corners_detected": corners is not None,
        "quality": quality,
        "transformed_rois": transformed_rois,
    }

    return image, meta
