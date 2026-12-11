"""
Priority 4: Vision-Backbone Dot-Matrix CRNN (CNN + BiGRU + CTC) Trainer & ONNX Exporter.

Unlike `SVTRCalibrationAdapter` (which only sees frozen SVTR softmax probabilities),
`DotMatrixVisionCRNN` processes raw pixels directly through a lightweight CNN backbone
+ 2-layer BiGRU + CTC head, trained with a 3-stage Progressive "Makin Burik" Curriculum:
  - Stage 1 (Epochs  1..12): Clean + Level 1-2 (stabilize digit shapes)
  - Stage 2 (Epochs 13..28): Add Level 3 Burik C50H (low-res blur + shadows)
  - Stage 3 (Epochs 29..45): Add Level 4 Ekstrem (dry ribbon + heavy JPEG + missing pins)

Run locally on laptop/GPU (where PyTorch is installed):
    python train_priority4_ml.py --dataset dataset/curriculum_burik --epochs 45

Outputs:
    models/vision_crnn_burik/digit_vision_crnn.pt
    models/vision_crnn_burik/digit_vision_crnn.onnx   (offline CPU/C50H deployment!)
    models/vision_crnn_burik/yolo_form4t.yaml         (ready for YOLO11n/12n layout training)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import cv2
import numpy as np

DIGITS = "0123456789"
BLANK_IDX = 0
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(DIGITS)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(DIGITS)}
NUM_CLASSES = len(DIGITS) + 1  # 0=blank, 1..10='0'..'9'


from dotmatrix_reocr import preprocess_crop_for_vision_cnn as preprocess_crop_for_cnn


def write_yolo_layout_config(out_dir: str) -> str:
    """Write ready-to-use YOLO11n/YOLO12n 4-class Form 4T layout training YAML."""
    os.makedirs(out_dir, exist_ok=True)
    yaml_path = os.path.join(out_dir, "yolo_form4t.yaml")
    content = """# Form 4T Layout Detector Config (YOLO11n / YOLO12n -> ONNX INT8)
# Train locally with:
#   yolo detect train model=yolo11n.pt data=models/vision_crnn_burik/yolo_form4t.yaml imgsz=1024 epochs=80
#   yolo export model=runs/detect/train/weights/best.pt format=onnx opset=12 simplify=True

path: dataset/yolo_form4t
train: images/train
val: images/val

names:
  0: table_body
  1: row_strip
  2: qty_cell
  3: total_box
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)
    return yaml_path


def _augment_cnn_norm(norm_chw: np.ndarray, rng: random.Random) -> np.ndarray:
    """Fast online stochastic augmentation on normalized `(1, 32, 128)` tensors to curb overfitting."""
    arr = norm_chw[0]  # (32, 128), paper ~ +1.0, ink ~ -1.0
    if rng.random() < 0.78:
        ang = rng.uniform(-3.5, 3.5) if rng.random() < 0.45 else 0.0
        sx = rng.uniform(0.92, 1.08) if rng.random() < 0.40 else 1.0
        dx = rng.randint(-3, 3)
        dy = rng.randint(-1, 1)
        M = cv2.getRotationMatrix2D((64.0, 16.0), ang, sx)
        M[0, 2] += dx
        M[1, 2] += dy
        arr = cv2.warpAffine(arr, M, (128, 32), borderValue=1.0)
    if rng.random() < 0.70:
        alpha = rng.uniform(0.80, 1.20)
        beta = rng.uniform(-0.12, 0.12)
        arr = np.clip(arr * alpha + beta, -1.0, 1.0)
    if rng.random() < 0.50:
        noise = np.random.normal(0.0, rng.uniform(0.015, 0.065), size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, -1.0, 1.0)
    if rng.random() < 0.28:
        arr = cv2.GaussianBlur(arr, (3, 3), rng.uniform(0.45, 0.85))
    return arr[np.newaxis, :, :].astype(np.float32)


def load_external_digit_folder(external_dir: str | None) -> List[Tuple[np.ndarray, str, int, str, str]]:
    """
    Load optional external printed-digit dataset (e.g. Kaggle Printed Digits `<label>/*.png`
    or `labels.jsonl` manifest) into normalized pretraining tuples.
    """
    if not external_dir or not os.path.isdir(external_dir):
        return []
    loaded: List[Tuple[np.ndarray, str, int, str, str]] = []
    manifest_p = os.path.join(external_dir, "labels.jsonl")
    if os.path.isfile(manifest_p):
        with open(manifest_p, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                lbl = "".join(ch for ch in str(rec.get("label") or rec.get("label_text") or "") if ch.isdigit())
                ip = os.path.join(external_dir, str(rec.get("image_path") or ""))
                if not lbl or not os.path.isfile(ip):
                    continue
                im = cv2.imread(ip)
                if im is not None:
                    loaded.append((preprocess_crop_for_cnn(im), lbl, 1, f"ext_{idx // 16}", "external_dataset"))
        return loaded

    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
    for entry in sorted(os.listdir(external_dir)):
        sub = os.path.join(external_dir, entry)
        lbl = "".join(ch for ch in entry if ch.isdigit())
        if not lbl or not os.path.isdir(sub):
            continue
        for idx, fn in enumerate(sorted(os.listdir(sub))):
            if not fn.lower().endswith(valid_exts):
                continue
            im = cv2.imread(os.path.join(sub, fn))
            if im is not None:
                loaded.append((preprocess_crop_for_cnn(im), lbl, 1, f"ext_{lbl}_{idx // 16}", "external_dataset"))
    return loaded


def _discover_printed_fonts() -> List[str]:
    candidates = [
        "OCR-A BT.ttf", "OCR-B 10 BT.ttf", "OCRAEXT.TTF",
        "CascadiaMono.ttf", "consola.ttf", "cour.ttf", "lucon.ttf",
        "arial.ttf", "bahnschrift.ttf", "tahoma.ttf",
    ]
    win_fonts = r"C:\Windows\Fonts"
    found: List[str] = []
    if os.path.isdir(win_fonts):
        for fn in candidates:
            fp = os.path.join(win_fonts, fn)
            if os.path.isfile(fp):
                found.append(fp)
    return found


def generate_multifont_printed_pretrain_crops(
    count: int = 2200,
    seed: int = 42,
) -> List[Tuple[np.ndarray, str, int, str, str]]:
    """
    Generate diverse multi-font printed & degraded 9-pin digit sequences for Stage-A
    backbone pretraining (covering OCR-A/OCR-B/Monospace fonts + confusion pairs).
    """
    from PIL import Image, ImageDraw, ImageFont
    from degradation_curriculum import degrade_image, render_realistic_9pin_digit_crop

    rng = random.Random(seed)
    np_rng_state = np.random.get_state()
    np.random.seed(seed)
    font_paths = _discover_printed_fonts()
    pil_fonts: Dict[Tuple[str, int], Any] = {}
    hard_pairs = [
        "65", "66", "68", "69", "50", "58", "59", "80", "89", "88",
        "16", "17", "44", "55", "56", "73", "79", "27", "35", "95", "60", "63",
    ]
    out: List[Tuple[np.ndarray, str, int, str, str]] = []
    try:
        for i in range(int(count)):
            if i < 20:
                lbl = str(i % 10)
            elif i % 3 == 0:
                lbl = hard_pairs[i % len(hard_pairs)]
            elif rng.random() < 0.18:
                lbl = str(rng.randint(1, 9))
            elif rng.random() < 0.84:
                lbl = str(rng.randint(10, 99))
            else:
                lbl = str(rng.randint(100, 999))

            lvl = (i % 4) + 1
            use_pil = bool(font_paths) and (i % 2 == 0)
            if use_pil:
                fp = font_paths[(i // 2) % len(font_paths)]
                fsize = rng.randint(19, 26)
                fkey = (fp, fsize)
                if fkey not in pil_fonts:
                    try:
                        pil_fonts[fkey] = ImageFont.truetype(fp, fsize)
                    except Exception:
                        pil_fonts[fkey] = None
                fobj = pil_fonts.get(fkey)
                if fobj is not None:
                    bg = rng.randint(212, 245)
                    pil_im = Image.new("L", (96, 36), color=bg)
                    draw = ImageDraw.Draw(pil_im)
                    bbox = draw.textbbox((0, 0), lbl, font=fobj)
                    tw = max(1, bbox[2] - bbox[0])
                    th = max(1, bbox[3] - bbox[1])
                    ox = max(4, min(92 - tw, (96 - tw) // 2 + rng.randint(-6, 6)))
                    oy = max(2, min(34 - th, (36 - th) // 2 - bbox[1] + rng.randint(-2, 2)))
                    ink = rng.randint(25, 105)
                    draw.text((ox, oy), lbl, fill=ink, font=fobj)
                    arr = cv2.cvtColor(np.array(pil_im, dtype=np.uint8), cv2.COLOR_GRAY2BGR)
                    # Optionally apply sparse horizontal dot-matrix pin mask
                    if rng.random() < 0.45:
                        arr[::2, ::2] = np.minimum(245, arr[::2, ::2].astype(np.int32) + rng.randint(18, 45)).astype(np.uint8)
                else:
                    arr = render_realistic_9pin_digit_crop(lbl, rng)
            else:
                arr = render_realistic_9pin_digit_crop(lbl, rng)

            deg = degrade_image(arr, level=lvl, rng=rng, is_crop=True)
            out.append((preprocess_crop_for_cnn(deg), lbl, lvl, f"pre_{i // 16}", "pretrain_multifont"))
    finally:
        np.random.set_state(np_rng_state)
    return out


def _run_ctc_epoch(model, optimizer, ctc_loss, items, batch_size: int, device, aug_rng: random.Random) -> float:
    import torch

    random.shuffle(items)
    model.train()
    losses: List[float] = []
    for s in range(0, len(items), batch_size):
        batch = items[s : s + batch_size]
        aug_imgs = [_augment_cnn_norm(b[0], aug_rng) for b in batch]
        xb = torch.from_numpy(np.stack(aug_imgs, axis=0)).to(device)
        targets, t_lens = [], []
        for _, lbl, _, _, _ in batch:
            seq = [CHAR_TO_IDX[c] for c in lbl if c in CHAR_TO_IDX]
            targets.extend(seq)
            t_lens.append(len(seq))
        tgt_t = torch.tensor(targets, dtype=torch.long, device=device)
        tlen_t = torch.tensor(t_lens, dtype=torch.long, device=device)

        optimizer.zero_grad()
        logits = model(xb)
        log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)
        in_lens = torch.full((xb.size(0),), logits.size(1), dtype=torch.long, device=device)
        loss = ctc_loss(log_probs, tgt_t, in_lens, tlen_t)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


def train_vision_crnn(
    dataset_dir: str,
    out_dir: str,
    epochs: int = 45,
    batch_size: int = 32,
    seed: int = 42,
    pretrain_epochs: int = 14,
    pretrain_samples: int = 2200,
    external_dir: str | None = None,
    resume_ckpt: str | None = None,
):
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch belum terpasang di lingkungan ini. Jalankan `python train_priority4_ml.py` "
            "di laptop/server lokal tempat PyTorch terpasang."
        ) from exc

    from crnn_digit_trainer import split_records_by_doc_group
    from dotmatrix_reocr import ctc_prefix_beam_search
    from ocr_engine import calculate_cer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    manifest_path = os.path.join(dataset_dir, "manifest.jsonl")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Manifest tidak ditemukan: {manifest_path}. Jalankan degradation_curriculum.py dulu.")

    records: List[Dict] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    loaded: List[Tuple[np.ndarray, str, int, str, str]] = []
    for idx, r in enumerate(records):
        p = os.path.join(dataset_dir, r["image_path"])
        if not os.path.isfile(p):
            continue
        im = cv2.imread(p)
        if im is None:
            continue
        src = str(r.get("source") or "real_operator_crop")
        doc_id = str(r.get("doc_id") or (f"syn_{idx // 16}" if "synthetic" in src else f"real_{idx}"))
        loaded.append((preprocess_crop_for_cnn(im), str(r["label"]), int(r.get("level", 1)), doc_id, src))

    if len(loaded) < 20:
        raise ValueError(f"Sampel terlalu sedikit ({len(loaded)}). Butuh minimal 20 sampel.")

    # Separate real crops vs synthetic crops so Val & Test ONLY evaluate unseen real documents (no leakage!)
    real_items = [x for x in loaded if "synthetic" not in x[4]]
    syn_items = [x for x in loaded if "synthetic" in x[4]]
    if len(real_items) >= 20:
        train_real, val_set, test_set, split_mode = split_records_by_doc_group(
            real_items, get_doc_id=lambda x: x[3], seed=seed
        )
        train_set = list(train_real) + list(syn_items)
    else:
        train_set, val_set, test_set, split_mode = split_records_by_doc_group(
            loaded, get_doc_id=lambda x: x[3], seed=seed
        )

    # Oversample rare / hard digits ('0', '5', '8', '9') inside training list
    extra_rare = [item for item in train_set if any(d in item[1] for d in ("0", "5", "8", "9")) and "synthetic" not in item[4]]
    train_set = train_set + extra_rare[: max(0, len(train_set) // 4)]

    class DotMatrixVisionCRNN(nn.Module):
        """Regularized Pixel-to-Sequence CNN + BiGRU + CTC for blurry dot-matrix digits."""

        def __init__(self, num_classes: int = NUM_CLASSES):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
                nn.MaxPool2d(2, 2),  # 16x64
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Dropout2d(0.20),
                nn.MaxPool2d(2, 2),  # 8x32
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.SiLU(),
                nn.Dropout2d(0.20),
                nn.MaxPool2d((2, 1), (2, 1)),  # 4x32
                nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.SiLU(),
                nn.AdaptiveAvgPool2d((1, 32)),  # 1x32 -> T=32 timesteps
            )
            self.rnn = nn.GRU(128, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
            self.head_drop = nn.Dropout(0.30)
            self.head = nn.Linear(192, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.cnn(x).squeeze(2).permute(0, 2, 1)  # (B, T=32, 128)
            seq, _ = self.rnn(feat)
            return self.head(self.head_drop(seq))  # (B, T=32, 11)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DotMatrixVisionCRNN().to(device)
    resumed_weights = False
    if resume_ckpt and os.path.isfile(resume_ckpt):
        ckpt_data = torch.load(resume_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt_data["state_dict"])
        resumed_weights = True
        print(f"Resumed Vision-CRNN weights from {resume_ckpt} (prev val={ckpt_data.get('val_exact_acc')})")
    ctc_loss = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    aug_rng = random.Random(seed)

    os.makedirs(out_dir, exist_ok=True)
    write_yolo_layout_config(out_dir)

    # Stage A: Pretrain backbone on diverse multi-font printed digits + optional external folder
    ext_items = load_external_digit_folder(external_dir)
    pretrain_pool: List[Tuple[np.ndarray, str, int, str, str]] = []
    if int(pretrain_epochs) > 0:
        pretrain_pool = (
            generate_multifont_printed_pretrain_crops(count=int(pretrain_samples), seed=seed)
            + ext_items
            + list(syn_items)
        )
        pre_opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
        pre_sched = torch.optim.lr_scheduler.CosineAnnealingLR(pre_opt, T_max=max(2, int(pretrain_epochs)), eta_min=2e-4)
        for pep in range(1, int(pretrain_epochs) + 1):
            p_loss = _run_ctc_epoch(model, pre_opt, ctc_loss, pretrain_pool, batch_size, device, aug_rng)
            pre_sched.step()
            if pep % 4 == 0 or pep == int(pretrain_epochs):
                print(f"[Pretrain {pep:02d}/{pretrain_epochs}] n={len(pretrain_pool)} loss={p_loss:.4f}")

    # Stage B: Differential-LR Fine-Tuning on real Form 4T curriculum
    use_diff_lr = bool(pretrain_pool or resumed_weights)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.cnn.parameters(), "lr": 6.0e-4 if use_diff_lr else 2.0e-3},
            {"params": model.rnn.parameters(), "lr": 1.8e-3},
            {"params": model.head.parameters(), "lr": 2.0e-3},
        ],
        weight_decay=1.5e-3,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(2, epochs), eta_min=8e-5)

    best_acc = -1.0
    best_cer = 1.0
    best_path = os.path.join(out_dir, "digit_vision_crnn.pt")

    def _eval_split(split_items: List[Tuple[np.ndarray, str, int, str, str]]) -> Dict[str, Any]:
        if not split_items:
            return {"exact_acc": None, "cer": None, "high_conf_precision": None, "confusions": []}
        model.eval()
        hits = 0
        cer_sum = 0.0
        hi_tot = 0
        hi_hit = 0
        conf_counts: Dict[Tuple[str, str], int] = {}
        with torch.no_grad():
            vx = torch.from_numpy(np.stack([v[0] for v in split_items], axis=0)).to(device)
            v_probs = torch.softmax(model(vx), dim=-1).cpu().numpy()
            for idx, (_, gt_lbl, _, _, _) in enumerate(split_items):
                hyps = ctc_prefix_beam_search(v_probs[idx], blank_idx=BLANK_IDX, beam_width=6, top_k=1)
                pred = hyps[0][0] if hyps else ""
                p_conf = float(hyps[0][1]) if hyps else 0.0
                is_hit = pred == gt_lbl
                if is_hit:
                    hits += 1
                else:
                    conf_counts[(gt_lbl, pred)] = conf_counts.get((gt_lbl, pred), 0) + 1
                if p_conf >= 0.86:
                    hi_tot += 1
                    if is_hit:
                        hi_hit += 1
                cer_sum += calculate_cer(gt_lbl, pred)
        n = float(len(split_items))
        top_c = [
            {"gt": k[0], "pred": k[1], "count": v}
            for k, v in sorted(conf_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
        ]
        return {
            "exact_acc": round(hits / n, 4),
            "cer": round(cer_sum / n, 4),
            "high_conf_precision": round(hi_hit / float(hi_tot), 4) if hi_tot > 0 else None,
            "confusions": top_c,
        }

    for ep in range(1, epochs + 1):
        max_lvl = 2 if ep <= int(epochs * 0.25) else (3 if ep <= int(epochs * 0.58) else 4)
        active_train = [item for item in train_set if item[2] <= max_lvl]
        ep_loss = _run_ctc_epoch(model, optimizer, ctc_loss, active_train, batch_size, device, aug_rng)
        scheduler.step()

        val_res = _eval_split(val_set)
        val_acc = float(val_res["exact_acc"] or 0.0)
        val_cer = float(val_res["cer"] or 1.0)
        if val_acc > best_acc or (val_acc == best_acc and val_cer < best_cer):
            best_acc = val_acc
            best_cer = val_cer
            torch.save({"state_dict": model.state_dict(), "val_exact_acc": val_acc, "val_cer": val_cer}, best_path)

        if ep % 5 == 0 or ep == epochs:
            print(f"[Epoch {ep:02d}/{epochs}] curriculum<=L{max_lvl} loss={ep_loss:.4f} val_exact_acc={val_acc:.1%} val_cer={val_cer:.2%}")

    # Export best checkpoint to standalone ONNX and measure unbiased Train / Val / Test metrics
    import inspect
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True)["state_dict"])
    model.eval().cpu()

    train_eval_subset = train_set[: min(len(train_set), 400)]
    train_eval = _eval_split(train_eval_subset)
    val_eval = _eval_split(val_set)
    test_eval = _eval_split(test_set)

    onnx_path = os.path.join(out_dir, "digit_vision_crnn.onnx")
    dummy = torch.randn(1, 1, 32, 128)
    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    if "external_data" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["external_data"] = False
    torch.onnx.export(model, dummy, onnx_path, **export_kwargs)
    meta_path = os.path.join(out_dir, "vision_crnn_meta.json")
    meta_out = {
        "split_mode": split_mode,
        "pretrain_epochs": int(pretrain_epochs),
        "pretrain_samples": len(pretrain_pool),
        "external_samples": len(ext_items),
        "train_count": len(train_set),
        "val_count": len(val_set),
        "test_count": len(test_set),
        "train_exact_acc": train_eval["exact_acc"],
        "val_exact_acc": val_eval["exact_acc"],
        "val_cer": val_eval["cer"],
        "test_exact_acc": test_eval["exact_acc"],
        "test_cer": test_eval["cer"],
        "high_conf_precision": test_eval["high_conf_precision"] if test_eval["high_conf_precision"] is not None else val_eval["high_conf_precision"],
        "top_confusions": test_eval["confusions"] or val_eval["confusions"],
        "epochs": int(epochs),
    }
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta_out, mf, indent=2)
    print(f"Exported ONNX -> {onnx_path} (val={val_eval['exact_acc']:.1%}, test={test_eval['exact_acc']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Priority 4 Vision-Backbone CRNN on Progressive Burik Curriculum")
    parser.add_argument("--dataset", default=os.path.join("dataset", "curriculum_burik"))
    parser.add_argument("--out", default=os.path.join("models", "vision_crnn_burik"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--pretrain-epochs", type=int, default=14)
    parser.add_argument("--pretrain-samples", type=int, default=2200)
    parser.add_argument("--external-dir", default=None)
    parser.add_argument("--resume-ckpt", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train_vision_crnn(
        args.dataset,
        args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pretrain_epochs=args.pretrain_epochs,
        pretrain_samples=args.pretrain_samples,
        external_dir=args.external_dir,
        resume_ckpt=args.resume_ckpt,
    )
