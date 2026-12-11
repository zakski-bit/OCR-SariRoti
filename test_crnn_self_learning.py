import json
import os
import shutil
import tempfile
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from test_dotmatrix_reocr import make_synthetic_dotmatrix_cell


class TestSelfLearningDatasetAndCRNN(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="sl_test_")
        self.db_path = os.path.join(self.tmpdir, "test_qc.db")
        self.dataset_dir = os.path.join(self.tmpdir, "dataset_sl")
        self.model_dir = os.path.join(self.tmpdir, "model_sl")
        self.crops_dir = os.path.join(self.tmpdir, "crops", "upload_999")
        os.makedirs(self.crops_dir, exist_ok=True)

        from database import init_db

        init_db(self.db_path)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _create_crop_file(self, filename: str, label: str, step: int = 2, ink: int = 45) -> str:
        img = make_synthetic_dotmatrix_cell(label, width=96, height=36, dot_radius=1, dot_step=step, ink_intensity=ink)
        path = os.path.join(self.crops_dir, filename)
        cv2.imwrite(path, img)
        return path

    def test_collect_triage_sample_archives_crop_even_after_source_deleted_and_dedups(self):
        from self_learning_dataset import collect_triage_sample, get_self_learning_stats, list_self_learning_samples

        src_crop = self._create_crop_file("qty_01.png", "80")

        # 1. Operator initially confirms 80
        sample1 = collect_triage_sample(
            doc_id="upload_999",
            row_id=1,
            plu="010692",
            verified_qty=80,
            crop_abs_path=src_crop,
            crop_rel_url="assets/crops/upload_999/qty_01.png",
            ocr_predicted_qty=88,
            ocr_conf=0.52,
            operator_action="MANUAL_INPUT",
            source_kind="DYNAMIC_UPLOAD",
            db_path=self.db_path,
            dataset_dir=self.dataset_dir,
        )
        self.assertEqual(sample1["qty_value"], 80)
        self.assertEqual(sample1["label_text"], "80")
        self.assertTrue(os.path.isfile(sample1["sample_image_abs"]))

        # 2. Delete original temporary crop dir (simulates deleting document tab)
        shutil.rmtree(self.crops_dir)
        self.assertFalse(os.path.exists(src_crop))
        # Archival dataset PNG MUST still exist intact!
        self.assertTrue(os.path.isfile(sample1["sample_image_abs"]))

        # 3. Operator edits same (doc_id, row_id) from 80 -> 86: must deduplicate / update, not duplicate
        sample2 = collect_triage_sample(
            doc_id="upload_999",
            row_id=1,
            plu="010692",
            verified_qty=86,
            crop_abs_path=sample1["sample_image_abs"],
            crop_rel_url="assets/crops/upload_999/qty_01.png",
            ocr_predicted_qty=88,
            ocr_conf=0.52,
            operator_action="MANUAL_INPUT",
            source_kind="DYNAMIC_UPLOAD",
            db_path=self.db_path,
            dataset_dir=self.dataset_dir,
        )
        samples = list_self_learning_samples(db_path=self.db_path)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["qty_value"], 86)

        stats = get_self_learning_stats(db_path=self.db_path)
        self.assertEqual(stats["total_samples"], 1)
        self.assertEqual(stats["corrections_count"], 1)
        self.assertEqual(stats["digit_distribution"]["8"], 1)
        self.assertEqual(stats["digit_distribution"]["6"], 1)

        manifest_path = os.path.join(self.dataset_dir, "labels.jsonl")
        self.assertTrue(os.path.isfile(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["label_text"], "86")

    def test_crnn_trainer_learns_dotmatrix_digits_and_saves_active_model(self):
        from self_learning_dataset import collect_triage_sample, list_self_learning_samples
        from crnn_digit_trainer import fine_tune_digit_model, predict_with_custom_crnn

        # Collect 16 diverse dot-matrix labeled crops across numbers
        labels = ["80", "24", "36", "62", "15", "47", "89", "30", "17", "53", "44", "97", "12", "68", "25", "79"]
        for idx, lbl in enumerate(labels, start=1):
            p = self._create_crop_file(f"qty_{idx:02d}.png", lbl, step=2, ink=45)
            collect_triage_sample(
                doc_id="upload_train_doc",
                row_id=idx,
                plu="010692",
                verified_qty=int(lbl),
                crop_abs_path=p,
                crop_rel_url=f"assets/crops/upload_999/qty_{idx:02d}.png",
                ocr_predicted_qty=None,
                ocr_conf=0.40,
                operator_action="MANUAL_INPUT",
                source_kind="DYNAMIC_UPLOAD",
                db_path=self.db_path,
                dataset_dir=self.dataset_dir,
            )

        samples = list_self_learning_samples(db_path=self.db_path)
        self.assertEqual(len(samples), 16)

        result = fine_tune_digit_model(
            samples=samples,
            model_dir=self.model_dir,
            dataset_dir=self.dataset_dir,
            epochs=18,
            min_samples=10,
            use_synthetic_anchor=True,
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["num_samples"], 16)
        self.assertGreater(result["val_count"], 0)
        self.assertLess(result["final_loss"], 1.5)
        self.assertTrue(os.path.isfile(os.path.join(self.model_dir, "digit_crnn_best.pt")))
        self.assertTrue(os.path.isfile(os.path.join(self.model_dir, "model_meta.json")))
        self.assertTrue(result["active"])

        # Test prediction on an unseen dot-matrix crop (not in training list: "64" / "28")
        unseen_80 = make_synthetic_dotmatrix_cell("80", width=96, height=36, dot_radius=1, dot_step=2, ink_intensity=45)
        pred = predict_with_custom_crnn(unseen_80, model_dir=self.model_dir)
        self.assertIsNotNone(pred)
        self.assertTrue(pred["digit_text"].isdigit())
        self.assertEqual(pred["value"], 80, f"Trained CRNN failed unseen 80: {pred}")
        self.assertGreater(pred["conf"], 0.60)

    def test_stage2_reocr_consults_active_custom_crnn_model(self):
        from self_learning_dataset import collect_triage_sample, list_self_learning_samples
        from crnn_digit_trainer import fine_tune_digit_model
        from dotmatrix_reocr import recognize_qty_crop_digits
        from ocr_engine import RAPID_OCR_ENGINE

        labels = ["80", "24", "36", "62", "45", "19", "73", "58", "90", "14", "27", "65"]
        for idx, lbl in enumerate(labels, start=1):
            p = self._create_crop_file(f"qty_{idx:02d}.png", lbl, step=2, ink=45)
            collect_triage_sample(
                doc_id="upload_ens",
                row_id=idx,
                plu="007002",
                verified_qty=int(lbl),
                crop_abs_path=p,
                crop_rel_url="",
                ocr_predicted_qty=None,
                ocr_conf=0.5,
                operator_action="MANUAL_INPUT",
                db_path=self.db_path,
                dataset_dir=self.dataset_dir,
            )

        fine_tune_digit_model(
            samples=list_self_learning_samples(db_path=self.db_path),
            model_dir=self.model_dir,
            dataset_dir=self.dataset_dir,
            epochs=16,
            min_samples=10,
            use_synthetic_anchor=True,
        )

        probe = make_synthetic_dotmatrix_cell("36", width=96, height=36, dot_radius=1, dot_step=2, ink_intensity=45)
        res = recognize_qty_crop_digits(
            probe,
            text_rec=RAPID_OCR_ENGINE.text_rec,
            custom_model_dir=self.model_dir,
        )
        self.assertEqual(res["value"], 36)
        self.assertTrue(res.get("used_custom_model"))
        variant_names = [v["variant"] for v in res["variant_results"]]
        self.assertIn("custom_crnn_finetuned", variant_names)

    def test_api_triage_auto_collects_and_self_learning_endpoints_work(self):
        import server_api

        client = TestClient(server_api.app)

        # Before triage, fetch baseline self-learning status
        st0 = client.get("/api/self-learning/status")
        self.assertEqual(st0.status_code, 200)
        d0 = st0.json()
        self.assertIn("total_samples", d0)
        self.assertIn("target_recommended", d0)
        self.assertEqual(d0["target_recommended"], 100)

        # Upload a clean synthetic Form 4T doc so we don't mutate doc2 defaults
        receipt = np.full((1200, 900, 3), 235, dtype=np.uint8)
        cv2.putText(receipt, "PLU      NAMA BARANG               QTY     KONVERSI   BATCH", (25, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (35, 35, 35), 2)
        cv2.putText(receipt, "007002 SARI ROTI ZPR CREAMY CKT 55G", (25, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 35), 1)
        cv2.putText(receipt, "BAG", (460, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 35), 1)
        receipt[236:272, 540:636] = make_synthetic_dotmatrix_cell("80", width=96, height=36, dot_radius=1, dot_step=2, ink_intensity=45)
        cv2.putText(receipt, "1 * 1", (670, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 35), 1)

        ok, buf = cv2.imencode(".png", receipt)
        self.assertTrue(ok)
        up_resp = client.post(
            "/api/upload",
            files={"file": ("sl_api_test.png", buf.tobytes(), "image/png")},
        )
        self.assertEqual(up_resp.status_code, 200)
        doc_id = up_resp.json()["doc_id"]

        try:
            # Confirm row 1 via triage endpoint -> must automatically collect sample
            resp = client.post(
                f"/api/documents/{doc_id}/rows/1/confirm",
                json={"confirmed_qty": 80, "operator_action": "CANDIDATE_SELECTED", "note": "Test auto-collect"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.json().get("collected_sample"))

            # Delete uploaded temp document -> archived dataset PNG must survive!
            del_doc = client.delete(f"/api/documents/{doc_id}")
            self.assertEqual(del_doc.status_code, 200)

            samples_resp = client.get("/api/self-learning/samples?limit=20")
            self.assertEqual(samples_resp.status_code, 200)
            rows = samples_resp.json()["samples"]
            matched = [r for r in rows if r["doc_id"] == doc_id and r["row_id"] == 1]
            self.assertEqual(len(matched), 1)
            self.assertEqual(matched[0]["qty_value"], 80)

            # Verify image URL is served cleanly even after source document deletion
            img_resp = client.get(matched[0]["image_url"])
            self.assertEqual(img_resp.status_code, 200)

            # Clean up test sample so live DB stays pristine
            del_resp = client.delete(f"/api/self-learning/samples/{matched[0]['id']}")
            self.assertEqual(del_resp.status_code, 200)

            # Export manifest endpoint must succeed
            exp_resp = client.get("/api/self-learning/export")
            self.assertEqual(exp_resp.status_code, 200)
        finally:
            client.delete(f"/api/documents/{doc_id}")

    def test_frontend_self_learning_panel_present_without_ai_slop(self):
        with open("index.html", "r", encoding="utf-8") as f:
            html = f.read()
        self.assertIn('id="selfLearningCard"', html)
        self.assertIn("startSelfLearningTraining()", html)
        self.assertIn("harvestCurrentDocToDataset()", html)
        self.assertIn("toggleSelfLearningModel()", html)
        self.assertNotIn("animate-pulse", html)

    def test_group_split_by_doc_id_and_regularized_vision_trainer(self):
        import json
        from self_learning_dataset import collect_triage_sample, list_self_learning_samples
        from crnn_digit_trainer import fine_tune_digit_model
        from train_priority4_ml import train_vision_crnn

        # 6 distinct doc_ids so group split cleanly partitions Train / Val / Test without leakage
        doc_labels = {
            "doc_g1": ["80", "24", "36", "69"],
            "doc_g2": ["45", "19", "73", "58"],
            "doc_g3": ["90", "14", "27", "65"],
            "doc_g4": ["66", "68", "55", "95"],
            "doc_g5": ["12", "34", "89", "40"],
            "doc_g6": ["15", "79", "50", "88"],
        }
        for doc_id, lbls in doc_labels.items():
            for row_id, lbl in enumerate(lbls, start=1):
                p = self._create_crop_file(f"{doc_id}_{row_id}.png", lbl, step=2, ink=45)
                collect_triage_sample(
                    doc_id=doc_id,
                    row_id=row_id,
                    plu="007002",
                    verified_qty=int(lbl),
                    crop_abs_path=p,
                    crop_rel_url="",
                    ocr_predicted_qty=int(lbl),
                    ocr_conf=0.85,
                    operator_action="CONFIRMED",
                    db_path=self.db_path,
                    dataset_dir=self.dataset_dir,
                )

        res = fine_tune_digit_model(
            samples=list_self_learning_samples(db_path=self.db_path),
            model_dir=self.model_dir,
            dataset_dir=self.dataset_dir,
            epochs=12,
            min_samples=10,
            use_synthetic_anchor=True,
        )
        self.assertEqual(res.get("split_mode"), "doc_group_split")
        self.assertGreater(res.get("test_count", 0), 0)
        self.assertIn("test_exact_acc", res)
        self.assertIn("test_cer", res)
        self.assertIn("high_conf_precision", res)
        self.assertIn("train_exact_acc", res)

        # Verify Vision-CRNN grouped curriculum trainer exports ONNX + honest test metrics
        cur_dir = os.path.join(self.tmpdir, "mini_curr")
        crops_dir = os.path.join(cur_dir, "crops")
        os.makedirs(crops_dir, exist_ok=True)
        manifest_rows = []
        for g_idx in range(1, 7):
            for k, lbl in enumerate(["69", "80", "89", "55", "12"]):
                im = make_synthetic_dotmatrix_cell(lbl, width=96, height=36, dot_radius=1, dot_step=2, ink_intensity=45)
                fn = f"g{g_idx}_{k}.png"
                cv2.imwrite(os.path.join(crops_dir, fn), im)
                manifest_rows.append({
                    "image_path": f"crops/{fn}",
                    "label": lbl,
                    "level": (k % 4) + 1,
                    "doc_id": f"doc_{g_idx}",
                    "source": "real_operator_crop",
                })
        with open(os.path.join(cur_dir, "manifest.jsonl"), "w", encoding="utf-8") as mf:
            for r in manifest_rows:
                mf.write(json.dumps(r) + "\n")

        out_v = os.path.join(self.tmpdir, "vision_out")
        from train_priority4_ml import generate_multifont_printed_pretrain_crops, load_external_digit_folder

        ext_dir = os.path.join(self.tmpdir, "ext_printed")
        for d in ("5", "8"):
            os.makedirs(os.path.join(ext_dir, d), exist_ok=True)
            im_ext = make_synthetic_dotmatrix_cell(d, width=96, height=36, dot_radius=1, dot_step=1, ink_intensity=30)
            cv2.imwrite(os.path.join(ext_dir, d, "sample.png"), im_ext)

        ext_loaded = load_external_digit_folder(ext_dir)
        self.assertEqual(len(ext_loaded), 2)
        mf_crops = generate_multifont_printed_pretrain_crops(count=12, seed=42)
        self.assertEqual(len(mf_crops), 12)

        train_vision_crnn(
            cur_dir,
            out_v,
            epochs=3,
            batch_size=8,
            pretrain_epochs=2,
            pretrain_samples=20,
            external_dir=ext_dir,
        )
        with open(os.path.join(out_v, "vision_crnn_meta.json"), encoding="utf-8") as f:
            vmeta = json.load(f)
        self.assertEqual(vmeta.get("split_mode"), "doc_group_split")
        self.assertGreaterEqual(vmeta.get("pretrain_samples", 0), 22)
        self.assertEqual(vmeta.get("pretrain_epochs"), 2)
        self.assertIn("test_exact_acc", vmeta)
        self.assertIn("train_exact_acc", vmeta)
        self.assertTrue(os.path.isfile(os.path.join(out_v, "digit_vision_crnn.onnx")))


if __name__ == "__main__":
    unittest.main()
