"""
Exports & bundles all 100% offline assets for the Telpo C50H Android APK:
1. Extracts RapidOCR PP-OCRv4 character dictionary (`ppocr_keys.txt`) and SVTR feature indices (`svtr_feat_indices.json`).
2. Exports `SVTRCalibrationAdapter` (`models/custom_qty_crnn/digit_crnn_best.pt`) to `svtr_adapter.onnx`.
3. Exports `catalog_seed.json` from `database.INITIAL_CATALOG_SEED`.
4. Copies all 5 ONNX models + compiled React UI (`frontend/dist/`) into `android-c50h/app/src/main/assets/`.
5. Generates Android mipmap launcher icons from `assets/qualita-logo.png`.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Any, Dict

import numpy as np
import onnxruntime as ort
import rapidocr_onnxruntime
import torch
from PIL import Image, ImageDraw

from crnn_digit_trainer import (
    DEFAULT_MODEL_DIR,
    SVTRCalibrationAdapter,
    _get_svtr_feature_indices,
)
from database import INITIAL_CATALOG_SEED
from dotmatrix_reocr import _get_default_text_rec

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANDROID_DIR = os.path.join(BASE_DIR, "android-c50h")
APP_MAIN_DIR = os.path.join(ANDROID_DIR, "app", "src", "main")
ASSETS_DIR = os.path.join(APP_MAIN_DIR, "assets")
MODELS_OUT_DIR = os.path.join(ASSETS_DIR, "models")
WEB_OUT_DIR = os.path.join(ASSETS_DIR, "web")
RES_DIR = os.path.join(APP_MAIN_DIR, "res")


def export_ppocr_keys_and_svtr_indices(rec: Any) -> Dict[str, Any]:
    chars = list(getattr(getattr(rec, "postprocess_op", None), "character", []) or [])
    if not chars:
        raise RuntimeError("RapidOCR character dictionary is empty")
    keys_path = os.path.join(MODELS_OUT_DIR, "ppocr_keys.txt")
    with open(keys_path, "w", encoding="utf-8") as f:
        for ch in chars:
            f.write(ch.replace("\n", "") + "\n")

    feat_idxs = _get_svtr_feature_indices(rec)
    idx_path = os.path.join(MODELS_OUT_DIR, "svtr_feat_indices.json")
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump({"feat_indices": feat_idxs, "num_chars": len(chars)}, f)
    return {"keys_count": len(chars), "feat_dim": len(feat_idxs) + 1}


def export_svtr_adapter_onnx(feat_dim_fallback: int) -> str:
    pt_path = os.path.join(DEFAULT_MODEL_DIR, "digit_crnn_best.pt")
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    feat_dim = int(ckpt.get("feat_dim", feat_dim_fallback))
    hidden_size = int(ckpt.get("hidden_size", 40))

    model = SVTRCalibrationAdapter(feat_dim=feat_dim, hidden_size=hidden_size)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    onnx_out = os.path.join(MODELS_OUT_DIR, "svtr_adapter.onnx")
    dummy = torch.randn(1, 20, feat_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        onnx_out,
        input_names=["svtr_feats"],
        output_names=["digit_probs"],
        dynamic_axes={"svtr_feats": {0: "batch", 1: "seq"}, "digit_probs": {0: "batch", 1: "seq"}},
        opset_version=14,
        dynamo=False,
    )

    # Parity verify PyTorch vs ONNX Runtime
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    sess = ort.InferenceSession(onnx_out, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"svtr_feats": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff > 1e-4:
        raise AssertionError(f"SVTR ONNX parity mismatch: max_diff={max_diff}")
    return onnx_out


def copy_onnx_models():
    rapid_pkg = os.path.dirname(rapidocr_onnxruntime.__file__)
    for fname in (
        "ch_PP-OCRv4_det_infer.onnx",
        "ch_PP-OCRv4_rec_infer.onnx",
        "ch_ppocr_mobile_v2.0_cls_infer.onnx",
    ):
        src = os.path.join(rapid_pkg, "models", fname)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing RapidOCR model: {src}")
        shutil.copyfile(src, os.path.join(MODELS_OUT_DIR, fname))

    vision_src = os.path.join(BASE_DIR, "models", "vision_crnn_burik", "digit_vision_crnn.onnx")
    if not os.path.isfile(vision_src):
        raise FileNotFoundError(f"Missing Vision-CRNN ONNX: {vision_src}")
    shutil.copyfile(vision_src, os.path.join(MODELS_OUT_DIR, "digit_vision_crnn.onnx"))


def export_catalog_seed():
    out_path = os.path.join(ASSETS_DIR, "catalog_seed.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(INITIAL_CATALOG_SEED, f, ensure_ascii=False, indent=2)


def copy_web_dist():
    dist_dir = os.path.join(BASE_DIR, "frontend", "dist")
    if not os.path.isdir(dist_dir):
        raise FileNotFoundError(f"Build frontend first: {dist_dir}")
    if os.path.exists(WEB_OUT_DIR):
        shutil.rmtree(WEB_OUT_DIR)
    shutil.copytree(dist_dir, WEB_OUT_DIR)


def generate_launcher_icons():
    logo_src = os.path.join(BASE_DIR, "assets", "qualita-logo.png")
    if not os.path.isfile(logo_src):
        raise FileNotFoundError(f"Missing Qualita logo: {logo_src}")
    base = Image.open(logo_src).convert("RGBA")
    sizes = {
        "mipmap-mdpi": 48,
        "mipmap-hdpi": 72,
        "mipmap-xhdpi": 96,
        "mipmap-xxhdpi": 144,
        "mipmap-xxxhdpi": 192,
    }
    for folder, px in sizes.items():
        d = os.path.join(RES_DIR, folder)
        os.makedirs(d, exist_ok=True)
        resized = base.resize((px, px), Image.Resampling.LANCZOS)
        resized.save(os.path.join(d, "ic_launcher.png"), format="PNG")

        # Circular mask for ic_launcher_round.png
        mask = Image.new("L", (px, px), 0)
        draw = ImageDraw.Draw(mask)
        draw.ellipse((0, 0, px - 1, px - 1), fill=255)
        round_img = Image.new("RGBA", (px, px), (255, 255, 255, 0))
        round_img.paste(resized, (0, 0), mask)
        round_img.save(os.path.join(d, "ic_launcher_round.png"), format="PNG")


def main():
    os.makedirs(MODELS_OUT_DIR, exist_ok=True)
    rec = _get_default_text_rec()
    if rec is None:
        raise RuntimeError("Local RapidOCR text_rec engine unavailable")
    meta = export_ppocr_keys_and_svtr_indices(rec)
    export_svtr_adapter_onnx(meta["feat_dim"])
    copy_onnx_models()
    export_catalog_seed()
    copy_web_dist()
    generate_launcher_icons()
    print("ANDROID_ASSETS_READY", json.dumps(meta))


if __name__ == "__main__":
    main()
