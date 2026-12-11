"""
Test-Driven Development (TDD) Suite for Advanced Features:
1. Auto-Deskew & Perspective Transform (OpenCV)
2. Scientific Benchmark 4-Method Comparison Matrix (Thesis / Bab 4)
3. Formal Reconciliation Report Excel (.xlsx) Export & Berita Acara
"""

import os
import pytest
import numpy as np
import cv2
import openpyxl

from image_preprocessor import (
    order_points,
    four_point_transform,
    auto_deskew_and_straighten,
    calculate_text_skew_angle,
    camscanner_bw_scan,
)

from evaluator_benchmark import (
    run_scientific_benchmark,
    METRICS_METHOD_DEFINITIONS
)

from report_exporter import (
    generate_excel_report
)

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
DOC2_IMG_PATH = os.path.join(WORKSPACE_DIR, "assets", "doc2_upright.jpg")


def test_perspective_transform_geometry():
    """Verify order_points orders coordinates clockwise and four_point_transform extracts rectangular warp."""
    # Dummy quadrilateral points
    pts = np.array([[100, 50], [400, 30], [380, 280], [120, 290]], dtype="float32")
    ordered = order_points(pts)
    assert len(ordered) == 4
    # Top-left has smallest sum (x+y)
    assert ordered[0][0] <= ordered[1][0]
    
    # Test on synthetic image
    img = np.zeros((400, 500, 3), dtype="uint8")
    cv2.rectangle(img, (100, 50), (380, 280), (255, 255, 255), -1)
    
    warped = four_point_transform(img, ordered)
    assert warped is not None
    assert warped.shape[0] > 0 and warped.shape[1] > 0


def test_auto_deskew_on_document():
    """Verify auto_deskew_and_straighten processes a real document photo."""
    assert os.path.exists(DOC2_IMG_PATH), f"Missing {DOC2_IMG_PATH}"
    img = cv2.imread(DOC2_IMG_PATH)
    
    straightened, meta = auto_deskew_and_straighten(img)
    assert straightened is not None
    assert straightened.shape == img.shape
    assert "angle" in meta
    assert "transformed" in meta


def test_scientific_benchmark_evaluation():
    """Verify 4-method scientific benchmark matrix calculation for thesis evaluation (Bab 4)."""
    benchmark = run_scientific_benchmark(doc_id="doc2")
    
    assert "methods" in benchmark
    assert len(benchmark["methods"]) == 4
    
    method_keys = [m["key"] for m in benchmark["methods"]]
    assert "METHOD_A_BASELINE" in method_keys
    assert "METHOD_B_PREPROC" in method_keys
    assert "METHOD_C_CATALOG" in method_keys
    assert "METHOD_D_TRIAGE" in method_keys
    
    # Verify metric progression: Method D (Triage) should have highest Exact Match
    method_a = next(m for m in benchmark["methods"] if m["key"] == "METHOD_A_BASELINE")
    method_d = next(m for m in benchmark["methods"] if m["key"] == "METHOD_D_TRIAGE")
    
    assert method_d["exact_match_qty"] >= method_a["exact_match_qty"]
    assert method_d["exact_match_plu"] >= method_a["exact_match_plu"]
    assert "summary_table_markdown" in benchmark


def test_excel_report_generation(tmp_path):
    """Verify formal reconciliation Excel (.xlsx) file is generated with correct styling & totals."""
    out_file = str(tmp_path / "Berita_Acara_Test.xlsx")
    
    sample_doc = {
        "id": "doc2",
        "name": "Kertas Retur Jam 11:11:50",
        "filename": "doc2_upright.jpg",
        "signature": "11:11:50",
        "total_rows": 3,
        "total_qty": 149,
        "quarantined_count": 1,
        "rows": [
            {
                "id": 1,
                "plu": "010692",
                "name": "SARI ROTI TAWAR KUPAS CALCIUM",
                "unit": "BAG",
                "qty": 80,
                "conv": "1 * 1",
                "batch": "PRG 27/SEP/2026",
                "conf": "99.0%",
                "status": "CONFIRMED",
                "note": "Terbaca tegas"
            },
            {
                "id": 13,
                "plu": "007002",
                "name": "SARI ROTI ZPR CREAMY CKT 55G",
                "unit": "BAG",
                "qty": 85,
                "conv": "1 * 1",
                "batch": "PRG 27/SEP/2026",
                "conf": "79.2%",
                "status": "QUARANTINE",
                "note": "Margin < 15%: kandidat 85 vs 55"
            },
            {
                "id": 18,
                "plu": "007142",
                "name": "SARI ROTI TAWAR GANDUMKUPAS200G",
                "unit": "BAG",
                "qty": 48,
                "conv": "1 * 1",
                "batch": "PRG 27/SEP/2026",
                "conf": "99.0%",
                "status": "OPERATOR_CONFIRMED",
                "note": "Diverifikasi operator: 48"
            }
        ]
    }
    
    res_path = generate_excel_report(sample_doc, output_path=out_file)
    assert os.path.exists(res_path)
    assert os.path.getsize(res_path) > 1000
    
    # Load back with openpyxl to verify content structure
    wb = openpyxl.load_workbook(res_path)
    ws = wb.active
    assert "BERITA ACARA" in str(ws["B2"].value).upper()
    
    # Check rows exist
    found_item = False
    for row in ws.iter_rows(values_only=True):
        if "SARI ROTI TAWAR KUPAS CALCIUM" in [str(c) for c in row if c]:
            found_item = True
            break
    assert found_item, "Item name must be present in Excel table"


def _rotate_with_bounds(image: np.ndarray, angle_deg: float, bg_bgr=(215, 215, 215)) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_v = abs(M[0, 0])
    sin_v = abs(M[0, 1])
    new_w = int(round((h * sin_v) + (w * cos_v)))
    new_h = int(round((h * cos_v) + (w * sin_v)))
    M[0, 2] += (new_w / 2.0) - center[0]
    M[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=bg_bgr)


def test_wide_angle_text_deskew_corrects_12_and_minus_18_degrees():
    """Verify wide-range text skew detection & straightening handles 10..20 degree tilts."""
    assert os.path.exists(DOC2_IMG_PATH)
    img = cv2.imread(DOC2_IMG_PATH)
    assert img is not None

    for tilt_deg in (12.0, -18.0):
        tilted = _rotate_with_bounds(img, tilt_deg, bg_bgr=(205, 205, 205))
        straightened, meta = auto_deskew_and_straighten(tilted)
        # Positive warpAffine(+12°) requires compensating by approx -12°
        assert abs(meta["angle"] + tilt_deg) <= 2.2, f"Expected deskew ~{-tilt_deg}, got {meta['angle']}"
        residual = calculate_text_skew_angle(straightened)
        assert abs(residual) <= 1.5, f"Residual skew after deskew too large: {residual} for tilt {tilt_deg}"


def test_camscanner_bw_scan_produces_clean_high_contrast_monochrome():
    """Verify CamScanner B&W produces clean monochrome black-on-white output without losing dark ink."""
    assert os.path.exists(DOC2_IMG_PATH)
    img = cv2.imread(DOC2_IMG_PATH)
    # Inject synthetic warm shadow gradient to test illumination removal + B&W conversion
    h, w = img.shape[:2]
    grad = np.linspace(0.58, 1.0, w, dtype=np.float32)[None, :, None]
    shadowed = np.clip(img.astype(np.float32) * grad * np.array([[[0.88, 0.96, 1.02]]], dtype=np.float32), 0, 255).astype(np.uint8)

    bw = camscanner_bw_scan(shadowed)
    assert bw.shape == shadowed.shape
    assert np.array_equal(bw[:, :, 0], bw[:, :, 1]) and np.array_equal(bw[:, :, 1], bw[:, :, 2])
    gray = bw[:, :, 0]
    assert float(np.median(gray)) >= 242.0, f"Paper background not clean white: median={np.median(gray)}"
    assert int(np.percentile(gray, 1)) <= 70, f"Ink strokes washed out: p1={np.percentile(gray, 1)}"


def test_process_uploaded_document_camscanner_bw_and_11deg_tilt(tmp_path):
    """Verify tilted 11.5deg real receipt with CamScanner B&W mode extracts rows & saves monochrome scan."""
    real_dekat = os.path.join(WORKSPACE_DIR, "assets", "doc1_upright.jpg")
    if not os.path.isfile(real_dekat):
        pytest.skip("Real folded receipt fixture unavailable")
    from ocr_engine import process_uploaded_document

    img = cv2.imread(real_dekat)
    tilted = _rotate_with_bounds(img, 11.5, bg_bgr=(215, 215, 215))
    tilted_path = str(tmp_path / "tilted_11deg.jpg")
    bw_out_path = str(tmp_path / "scanned_bw.jpg")
    cv2.imwrite(tilted_path, tilted, [cv2.IMWRITE_JPEG_QUALITY, 95])

    res = process_uploaded_document(
        tilted_path,
        doc_id="test_tilt_11deg",
        crops_base_dir=str(tmp_path / "crops"),
        scan_mode="camscanner_bw",
        processed_image_out_path=bw_out_path,
    )
    assert os.path.isfile(bw_out_path)
    bw_saved = cv2.imread(bw_out_path)
    assert bw_saved is not None
    # Monochrome check (allowing minimal JPEG chroma rounding <= 4)
    diff_bg = np.max(np.abs(bw_saved[:, :, 0].astype(np.int16) - bw_saved[:, :, 2].astype(np.int16)))
    assert diff_bg <= 4
    assert res["total_rows"] >= 32, f"Expected >=32 rows on 11.5deg tilted receipt, got {res['total_rows']}"


def test_photocopy_straight_paper_with_tilted_inner_text():
    """Verify straight outer photocopy borders (0deg) with skewed inner text (+10deg / -14deg) still straighten."""
    assert os.path.exists(DOC2_IMG_PATH)
    src = cv2.imread(DOC2_IMG_PATH)
    sh, sw = src.shape[:2]

    for inner_tilt in (10.0, -14.0):
        # Straight 0° outer paper on dark tabletop frame (~65% area so contour warp triggers cleanly)
        canvas_h, canvas_w = int(sh * 1.18), int(sw * 1.18)
        scene = np.full((canvas_h, canvas_w, 3), (45, 45, 45), dtype=np.uint8)
        px1, px2 = int(canvas_w * 0.08), int(canvas_w * 0.92)
        py1, py2 = int(canvas_h * 0.06), int(canvas_h * 0.94)
        scene[py1:py2, px1:px2] = (232, 232, 232)

        # Rotate inner text content inside the straight paper sheet
        rotated_inner = cv2.warpAffine(
            src,
            cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), inner_tilt, 0.86),
            (sw, sh),
            flags=cv2.INTER_CUBIC,
            borderValue=(232, 232, 232),
        )
        # Paste centered inside the straight white photocopy paper
        iy1 = py1 + max(0, ((py2 - py1) - sh) // 2)
        ix1 = px1 + max(0, ((px2 - px1) - sw) // 2)
        copy_h = min(sh, py2 - iy1)
        copy_w = min(sw, px2 - ix1)
        scene[iy1:iy1 + copy_h, ix1:ix1 + copy_w] = rotated_inner[:copy_h, :copy_w]

        straightened, meta = auto_deskew_and_straighten(scene)
        assert abs(meta["angle"] + inner_tilt) <= 2.2, (
            f"Expected inner-text deskew ~{-inner_tilt}, got {meta['angle']} (corners={meta['corners_detected']})"
        )
        residual = calculate_text_skew_angle(straightened)
        assert abs(residual) <= 1.5, f"Residual inner text skew too high: {residual}"


def test_auto_deskew_transforms_custom_rois_across_rotation():
    """Verify normalized name_box & qty_box track accurately through auto-deskew rotation."""
    assert os.path.exists(DOC2_IMG_PATH)
    img = cv2.imread(DOC2_IMG_PATH)
    tilted = _rotate_with_bounds(img, 10.0, bg_bgr=(210, 210, 210))
    custom_rois = {
        "name_box": {"ymin": 0.20, "xmin": 0.14, "ymax": 0.84, "xmax": 0.54},
        "qty_box": {"ymin": 0.20, "xmin": 0.58, "ymax": 0.84, "xmax": 0.74},
    }
    rect, meta = auto_deskew_and_straighten(tilted, scan_rois=custom_rois)
    trois = meta.get("transformed_rois")
    assert trois and "name_box" in trois and "qty_box" in trois
    ny1, nx1, ny2, nx2 = trois["name_box"]
    qy1, qx1, qy2, qx2 = trois["qty_box"]
    rh, rw = rect.shape[:2]
    assert 0 <= ny1 < ny2 <= rh and 0 <= nx1 < nx2 <= rw
    assert 0 <= qy1 < qy2 <= rh and 0 <= qx1 < qx2 <= rw
    assert nx2 < qx1 + 20, f"Name box should stay left of Qty box after transform: {nx2} vs {qx1}"


def test_process_uploaded_document_custom_rois_focuses_name_and_qty(tmp_path):
    """Verify custom Name & Qty ROI boxes extract rows cleanly without header row and ignore clutter outside."""
    real_dekat = os.path.join(WORKSPACE_DIR, "assets", "doc1_upright.jpg")
    if not os.path.isfile(real_dekat):
        pytest.skip("Real folded receipt fixture unavailable")
    from ocr_engine import process_uploaded_document

    # Place custom boxes covering only Name + Qty columns on doc1_upright (qty_x=[0.64..0.68], row_y=[0.23..0.74])
    rois = {
        "name_box": {"ymin": 0.21, "xmin": 0.01, "ymax": 0.79, "xmax": 0.55},
        "qty_box": {"ymin": 0.21, "xmin": 0.62, "ymax": 0.79, "xmax": 0.70},
    }
    res = process_uploaded_document(
        real_dekat,
        doc_id="test_custom_rois",
        crops_base_dir=str(tmp_path / "crops"),
        scan_mode="camscanner_bw",
        scan_rois=rois,
    )
    assert res["total_rows"] >= 33, f"Expected >=33 rows from focused Name+Qty boxes, got {res['total_rows']}"
    assert abs(res["total_qty"] - 3379) <= 300, f"Focused Name+Qty total qty drifted unexpectedly: {res['total_qty']}"
