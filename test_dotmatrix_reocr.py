import os
import tempfile
import unittest

import cv2
import numpy as np


def make_synthetic_dotmatrix_cell(
    text: str,
    width: int = 96,
    height: int = 36,
    dot_radius: int = 1,
    dot_step: int = 2,
    ink_intensity: int = 45,
) -> np.ndarray:
    """
    Create a realistic low-contrast broken dot-matrix receipt cell image.
    Renders text cleanly first, then samples on an Epson-like pin grid so strokes
    consist of disconnected dots with gaps (simulating worn ribbon dot-matrix).
    """
    canvas = np.full((height, width), 232, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    org_x = max(8, (width - tw) // 2)
    org_y = max(th + 4, (height + th) // 2)
    cv2.putText(mask, text, (org_x, org_y), font, font_scale, 255, thickness, cv2.LINE_AA)

    # Sample printer pins so strokes have authentic horizontal/vertical pin gaps
    ys, xs = np.where(mask > 80)
    for y, x in zip(ys, xs):
        if (y % dot_step == 0) and (x % dot_step == 0):
            canvas[int(y), int(x)] = ink_intensity

    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


class TestDotMatrixRestorationAndReOCR(unittest.TestCase):
    def test_restore_dotmatrix_variants_bridges_dot_gaps(self):
        from dotmatrix_reocr import restore_dotmatrix_variants

        # Two vertical stroke segments (6px tall at 48px scale) separated by a 2px gap
        tiny = np.full((48, 80, 3), 240, dtype=np.uint8)
        tiny[20:26, 29:31] = [25, 25, 25]
        tiny[20:26, 33:35] = [25, 25, 25]

        variants = restore_dotmatrix_variants(tiny)
        self.assertGreaterEqual(len(variants), 4)

        names = [name for name, _ in variants]
        self.assertIn("orig_clean", names)
        self.assertIn("morph_light", names)
        self.assertIn("morph_strong_clahe", names)
        self.assertIn("binary_otsu_close", names)

        for _, v_img in variants:
            self.assertEqual(v_img.ndim, 3)
            self.assertEqual(v_img.dtype, np.uint8)
            self.assertGreaterEqual(v_img.shape[0], 48)

        # Verify morphological close actually bridged the white gap in morph_strong_clahe
        strong_img = dict(variants)["morph_strong_clahe"]
        gray_strong = cv2.cvtColor(strong_img, cv2.COLOR_BGR2GRAY)
        self.assertLess(int(gray_strong.min()), 140)
        orig_gray = cv2.cvtColor(dict(variants)["orig_clean"], cv2.COLOR_BGR2GRAY)
        self.assertGreater(int(np.sum(gray_strong < 180)), int(np.sum(orig_gray < 180)))

    def test_get_digit_allowed_indices_only_blank_and_digits(self):
        from dotmatrix_reocr import get_digit_allowed_indices
        from ocr_engine import RAPID_OCR_ENGINE

        self.assertIsNotNone(RAPID_OCR_ENGINE, "RAPID_OCR_ENGINE must be available locally")
        chars = RAPID_OCR_ENGINE.text_rec.postprocess_op.character
        allowed = get_digit_allowed_indices(chars)

        self.assertEqual(len(allowed), 11)
        self.assertEqual(allowed[0], 0)
        mapped = {chars[idx] for idx in allowed[1:]}
        self.assertEqual(mapped, set("0123456789"))

    def test_recognize_qty_crop_digits_reads_dotmatrix_digits_without_letters(self):
        from dotmatrix_reocr import recognize_qty_crop_digits
        from ocr_engine import RAPID_OCR_ENGINE

        for expected in ("80", "24", "36", "62"):
            cell = make_synthetic_dotmatrix_cell(expected, dot_radius=1, dot_step=2, ink_intensity=45)
            res = recognize_qty_crop_digits(cell, text_rec=RAPID_OCR_ENGINE.text_rec)

            self.assertIsInstance(res, dict)
            # Output digit_text must be strictly digits (or empty), never 'BO'/'B2'/'LE'
            self.assertTrue(
                res["digit_text"] == "" or res["digit_text"].isdigit(),
                f"Expected digits only for {expected}, got {res}",
            )
            self.assertEqual(
                res["value"],
                int(expected),
                f"Failed to read dot-matrix '{expected}': {res}",
            )
            self.assertGreaterEqual(res["conf"], 0.65)
            self.assertIn(int(expected), res["candidates"])

    def test_recognize_qty_crop_digits_empty_paper_returns_none(self):
        from dotmatrix_reocr import recognize_qty_crop_digits
        from ocr_engine import RAPID_OCR_ENGINE

        blank = np.full((40, 90, 3), 238, dtype=np.uint8)
        res = recognize_qty_crop_digits(blank, text_rec=RAPID_OCR_ENGINE.text_rec)

        self.assertIsNone(res["value"])
        self.assertEqual(res["digit_text"], "")
        self.assertEqual(res["candidates"], [])

    def test_extract_dynamic_rows_uses_stage2_reocr_for_garbled_qty(self):
        import ocr_engine

        # Build a clean 900x180 white receipt strip with:
        # Left: "007002 ROTI TAWAR" (recognized in Stage-1)
        # Right (Qty column ~ x=560..660): sparse dot-matrix "80" (garbled in mock Stage-1 as "BO")
        receipt = np.full((180, 900, 3), 236, dtype=np.uint8)
        cv2.putText(receipt, "007002 ROTI TAWAR", (90, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 2)

        qty_patch = make_synthetic_dotmatrix_cell("80", width=96, height=36, dot_radius=1, dot_step=2, ink_intensity=45)
        receipt[72:108, 555:651] = qty_patch

        with tempfile.TemporaryDirectory() as tmpdir:
            # Stage-1 rapidocr mock: product name read fine, Qty misread as non-numeric "BO"
            mock_stage1_boxes = [
                {"box": [74, 90, 108, 360], "text": "007002 ROTI TAWAR", "conf": 0.94},
                {"box": [72, 565, 108, 645], "text": "BO", "conf": 0.62},
            ]

            rows, _, _, _ = ocr_engine._extract_dynamic_rows_from_ocr(
                receipt, mock_stage1_boxes, doc_id="test_stage2_dm", doc_crop_dir=tmpdir
            )
            self.assertEqual(len(rows), 1)
            row = rows[0]

            # Stage-2 Re-OCR must rescue 80 from the Qty cell instead of leaving None or guessing 1
            self.assertEqual(row["qty"], 80, f"Expected Stage-2 Re-OCR to rescue 80, got {row}")
            self.assertIn(80, row["candidates"])
            self.assertIn("Stage-2", row.get("raw_ocr_qty", "") + " " + row.get("note", ""))

    def test_extract_dynamic_rows_rescues_skipped_faint_qty_from_column_band(self):
        import ocr_engine

        # Stage-1 completely skipped the Qty token (`text_det` missed '36'); Konversi '1' exists at right
        receipt = np.full((180, 900, 3), 236, dtype=np.uint8)
        cv2.putText(receipt, "007002 ZPR CREAMY CKT 55G", (70, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 40, 40), 2)
        cv2.putText(receipt, "BAG", (470, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 40, 40), 2)
        cv2.putText(receipt, "1 * 1", (710, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (40, 40, 40), 2)

        qty_patch = make_synthetic_dotmatrix_cell("36", width=96, height=36, dot_radius=1, dot_step=2, ink_intensity=45)
        receipt[72:108, 565:661] = qty_patch

        with tempfile.TemporaryDirectory() as tmpdir:
            mock_stage1_boxes = [
                {"box": [76, 70, 108, 430], "text": "007002 ZPR CREAMY CKT 55G", "conf": 0.96},
                {"box": [76, 470, 108, 520], "text": "BAG", "conf": 0.95},
                {"box": [76, 710, 108, 780], "text": "1 * 1", "conf": 0.95},
            ]

            rows, total_qty, quar, _ = ocr_engine._extract_dynamic_rows_from_ocr(
                receipt, mock_stage1_boxes, doc_id="test_stage2_skipped", doc_crop_dir=tmpdir
            )
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["qty"], 36, f"Expected Stage-2 to rescue skipped Qty 36, got {row}")
            self.assertEqual(total_qty, 36)
            self.assertIn("Stage-2", row.get("raw_ocr_qty", ""))
            # Ensure blank paper cell NEVER gets guessed as 1
            blank_receipt = np.full((180, 900, 3), 236, dtype=np.uint8)
            rows_blank, blank_qty, blank_quar, _ = ocr_engine._extract_dynamic_rows_from_ocr(
                blank_receipt, mock_stage1_boxes, doc_id="test_stage2_blank", doc_crop_dir=tmpdir
            )
            self.assertIsNone(rows_blank[0]["qty"])
            self.assertEqual(blank_qty, 0)
            self.assertEqual(blank_quar, 1)

    def test_vision_crnn_onnx_preprocessing_and_inference(self):
        import torch
        import torch.nn as nn
        from dotmatrix_reocr import preprocess_crop_for_vision_cnn, recognize_qty_crop_digits
        from ocr_engine import RAPID_OCR_ENGINE

        cell = make_synthetic_dotmatrix_cell("85", dot_radius=1, dot_step=2, ink_intensity=45)
        norm = preprocess_crop_for_vision_cnn(cell)
        self.assertEqual(norm.shape, (1, 32, 128))
        self.assertEqual(norm.dtype, np.float32)
        self.assertGreaterEqual(float(norm.min()), -1.001)
        self.assertLessEqual(float(norm.max()), 1.001)

        # Build a deterministic ONNX model predicting "85" cleanly across 32 timesteps
        class StubVisionONNX(nn.Module):
            def forward(self, x):
                b = x.shape[0]
                logits = torch.full((b, 32, 11), -6.0, dtype=torch.float32)
                logits[:, :, 0] = 6.0  # blank
                logits[:, 2:4, 0] = -6.0
                logits[:, 2:4, 9] = 6.0  # '8' (index 8+1=9)
                logits[:, 8:10, 0] = -6.0
                logits[:, 8:10, 6] = 6.0  # '5' (index 5+1=6)
                return logits

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "digit_vision_crnn.onnx")
            torch.onnx.export(
                StubVisionONNX().eval(),
                torch.randn(1, 1, 32, 128),
                onnx_path,
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                opset_version=14,
                dynamo=False,
            )

            res_with = recognize_qty_crop_digits(
                cell,
                text_rec=RAPID_OCR_ENGINE.text_rec,
                vision_onnx_path=onnx_path,
            )
            self.assertTrue(res_with.get("used_vision_crnn_onnx"))
            v_variants = [v for v in res_with["variant_results"] if v["variant"] == "vision_crnn_burik_onnx"]
            self.assertEqual(len(v_variants), 1)
            self.assertEqual(v_variants[0]["value"], 85)

            res_missing = recognize_qty_crop_digits(
                cell,
                text_rec=RAPID_OCR_ENGINE.text_rec,
                vision_onnx_path=os.path.join(tmpdir, "missing.onnx"),
            )
            self.assertFalse(res_missing.get("used_vision_crnn_onnx", False))

    def test_weighted_consensus_and_penalize_8_collapse(self):
        from unittest import mock
        import dotmatrix_reocr
        import ocr_engine

        cell = make_synthetic_dotmatrix_cell("79", dot_radius=1, dot_step=2, ink_intensity=45)
        # Stub 4 RapidOCR restored views: 3 agree on '79', 1 binary view dissents on '73'
        stub_beams = [
            [("79", 0.96), ("78", 0.03)],
            [("79", 0.95), ("73", 0.04)],
            [("79", 0.97), ("78", 0.02)],
            [("73", 0.85), ("79", 0.10)],
        ]
        with mock.patch.object(dotmatrix_reocr, "_run_digit_constrained_rec_beam", return_value=stub_beams), \
             mock.patch.object(dotmatrix_reocr, "predict_with_vision_crnn_onnx", return_value={"value": 73, "digit_text": "73", "conf": 0.62, "weight": 0.50, "beam_top_k": [("73", 0.62)]}):
            res = dotmatrix_reocr.recognize_qty_crop_digits(cell, text_rec=object())

        self.assertEqual(res["value"], 79)
        self.assertTrue(res.get("strong_consensus"), f"Expected strong_consensus=True: {res}")
        self.assertGreaterEqual(res.get("agree_count", 0), 3)
        self.assertGreaterEqual(res["conf"], 0.90)

        # Stage-2 refinement should auto-confirm when Stage-1 agrees with strong consensus
        parsed_in = {
            "qty": 79,
            "candidates": [79, 73],
            "confs": [0.82, 0.15],
            "status": "QUARANTINE",
            "note": "Keyakinan angka Qty rendah (82%)",
            "conf": "82.0%",
            "raw_ocr_qty": "79",
        }
        with mock.patch.object(ocr_engine, "recognize_qty_crop_digits", return_value=res):
            refined = ocr_engine._refine_qty_with_stage2(np.full((80, 120, 3), 240, dtype=np.uint8), parsed_in, (10, 40, 10, 80), text_rec=object())
        self.assertEqual(refined["status"], "CONFIRMED", f"Expected auto-CONFIRMED on strong consensus + Stage-1 match: {refined}")

        # Single-digit '8' collapse guard when expected_min_digits >= 2
        collapse_beams = [
            [("58", 0.90), ("59", 0.06)],
            [("58", 0.89), ("59", 0.07)],
            [("8", 0.92), ("58", 0.06)],
            [("8", 0.91), ("58", 0.05)],
        ]
        with mock.patch.object(dotmatrix_reocr, "_run_digit_constrained_rec_beam", return_value=collapse_beams), \
             mock.patch.object(dotmatrix_reocr, "predict_with_vision_crnn_onnx", return_value={"value": 8, "digit_text": "8", "conf": 0.70, "weight": 0.50, "beam_top_k": [("8", 0.70)]}):
            res2 = dotmatrix_reocr.recognize_qty_crop_digits(cell, text_rec=object(), expected_min_digits=2)
        self.assertEqual(res2["value"], 58, f"Expected 58 to beat collapsed single-digit '8': {res2}")


if __name__ == "__main__":
    unittest.main()
