"""
Hybrid HTR Trainer (`digit_htr_crnn.onnx` + `htr_line_crnn.onnx`) for the cloned
`qc-roti-hybrid-htr` project.

Trains TWO dedicated lightweight offline ONNX models WITHOUT touching or degrading
the existing dot-matrix models (`svtr_adapter.onnx`, `digit_vision_crnn.onnx`):
  1. `digit_htr_crnn.onnx` (32x128 -> digits 0-9):
     Trained on handwritten multi-digit sequences (EMNIST Digits if available + realistic
     handwritten pen-stroke synthesizer + user's real handwritten crops in `dataset/handwritten_digits/`).
  2. `htr_line_crnn.onnx` (48x384 -> A-Z, 0-9, space, symbols):
     Trained on Sari Roti catalog names + realistic handwritten/cursive variations +
     user's real handwritten line crops in `dataset/handwritten_lines/`.

Run locally or on Google Colab T4 GPU:
    python train_htr_models.py --mode all --epochs 40
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from htr_engine import (
    DEFAULT_HTR_DIR,
    HTR_DIGIT_ALPHABET,
    HTR_LINE_ALPHABET,
    preprocess_htr_crop,
)


def _synthesize_handwritten_image(
    text: str,
    target_h: int,
    target_w: int,
    rng: random.Random,
) -> np.ndarray:
    """
    Synthesize realistic ballpoint-pen handwritten text/digits with:
    - cursive/italic slant shear
    - variable stroke thickness & per-character vertical jitter
    - blue or black ballpoint ink on slightly textured paper
    - optional light background lines & blur/JPEG noise
    """
    h = target_h + 16
    w = max(target_w, len(text) * 20 + 40)
    paper = rng.randint(220, 248)
    canvas = np.full((h, w, 3), paper, dtype=np.uint8)

    # Blue or dark-black ballpoint pen color (BGR)
    if rng.random() < 0.60:
        ink_bgr = (rng.randint(115, 185), rng.randint(25, 65), rng.randint(15, 45))  # Blue pen
    else:
        v = rng.randint(18, 65)
        ink_bgr = (v, v, v)  # Black pen

    fonts = [
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
    ]
    font = rng.choice(fonts)
    fscale = rng.uniform(0.75, 1.05) if target_h >= 40 else rng.uniform(0.65, 0.90)
    thick = rng.choice([1, 2, 2])

    x_cur = rng.randint(8, 20)
    base_y = int(h * 0.72)
    for ch in text:
        if ch == " ":
            x_cur += rng.randint(10, 18)
            continue
        dy = rng.randint(-3, 3)
        (cw, _), _ = cv2.getTextSize(ch, font, fscale, thick)
        if x_cur + cw + 4 >= w:
            break
        cv2.putText(canvas, ch, (x_cur, base_y + dy), font, fscale, ink_bgr, thick, cv2.LINE_AA)
        x_cur += max(6, cw + rng.randint(-2, 3))

    # Apply natural handwriting slant (horizontal shear) & slight tilt
    shear = rng.uniform(-0.18, 0.24)
    M_shear = np.float32([[1.0, shear, max(0.0, -shear * h)], [0.0, 1.0, 0.0]])
    canvas = cv2.warpAffine(canvas, M_shear, (w, h), borderMode=cv2.BORDER_REPLICATE)

    ang = rng.uniform(-3.0, 3.0)
    M_rot = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
    canvas = cv2.warpAffine(canvas, M_rot, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Tight crop around ink + subtle sensor blur/noise
    crop = canvas[4 : h - 4, 0 : min(w, max(64, x_cur + 18))]
    if rng.random() < 0.45:
        crop = cv2.GaussianBlur(crop, (3, 3), rng.uniform(0.4, 1.0))
    noise = np.random.normal(0.0, rng.uniform(2.0, 7.0), crop.shape).astype(np.float32)
    crop = np.clip(crop.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return crop


def _compose_emnist_multidigit_samples(count: int, rng: random.Random, cache_dir: str = "dataset/emnist_cache") -> List[Tuple[np.ndarray, str]]:
    """
    Download EMNIST Digits (real human handwritten digits via torchvision) and compose
    realistic 1-to-3 digit Form 4T Qty strips on paper background with blue/black ink.
    Gracefully returns [] if torchvision or internet is unavailable.
    """
    try:
        from torchvision.datasets import EMNIST
        os.makedirs(cache_dir, exist_ok=True)
        ds = EMNIST(root=cache_dir, split="digits", train=True, download=True)
    except Exception as exc:
        print(f"[EMNIST] Skip download ({exc}); continuing with synthetic + real samples.")
        return []

    by_digit: Dict[str, List[np.ndarray]] = {str(d): [] for d in range(10)}
    # Collect up to 600 real human glyph variations per digit 0..9
    limit_per_digit = 600
    for idx in range(len(ds)):
        img_pil, lbl_int = ds[idx]
        d_str = str(int(lbl_int))
        if len(by_digit[d_str]) < limit_per_digit:
            # EMNIST images are transposed (rotated 90° + flipped); transpose restores upright orientation
            arr = np.array(img_pil, dtype=np.uint8).T
            by_digit[d_str].append(arr)
        if all(len(v) >= limit_per_digit for v in by_digit.values()):
            break

    composed: List[Tuple[np.ndarray, str]] = []
    for _ in range(count):
        n_digs = rng.choices([1, 2, 3], weights=[0.20, 0.60, 0.20])[0]
        if n_digs == 1:
            num_str = str(rng.randint(1, 9))
        elif n_digs == 2:
            num_str = str(rng.randint(10, 99))
        else:
            num_str = str(rng.randint(100, 399))

        glyphs = [rng.choice(by_digit[ch]) for ch in num_str if by_digit[ch]]
        if not glyphs:
            continue

        h, w = 40, max(72, len(glyphs) * 24 + 24)
        paper = rng.randint(220, 248)
        canvas = np.full((h, w, 3), paper, dtype=np.uint8)
        if rng.random() < 0.60:
            ink_bgr = np.array([rng.randint(115, 185), rng.randint(25, 65), rng.randint(15, 45)], dtype=np.float32)
        else:
            v = float(rng.randint(18, 65))
            ink_bgr = np.array([v, v, v], dtype=np.float32)

        x_cur = rng.randint(6, 14)
        for g in glyphs:
            ys, xs = np.where(g > 35)
            if len(ys) > 0:
                g_crop = g[ys.min():ys.max()+1, xs.min():xs.max()+1]
            else:
                g_crop = g
            gh = rng.randint(22, 30)
            gw = max(8, min(26, int(round(g_crop.shape[1] * (gh / float(max(g_crop.shape[0], 1)))))))
            g_res = cv2.resize(g_crop, (gw, gh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            y0 = max(2, min(h - gh - 2, (h - gh) // 2 + rng.randint(-3, 3)))
            if x_cur + gw >= w - 2:
                break
            roi = canvas[y0:y0+gh, x_cur:x_cur+gw].astype(np.float32)
            alpha = g_res[:, :, np.newaxis]
            blended = roi * (1.0 - alpha) + ink_bgr * alpha
            canvas[y0:y0+gh, x_cur:x_cur+gw] = np.clip(blended, 0, 255).astype(np.uint8)
            x_cur += gw + rng.randint(1, 5)

        crop = canvas[:, :min(w, max(56, x_cur + 10))]
        composed.append((crop, num_str))
    print(f"[EMNIST] Composed {len(composed)} real-human multi-digit Qty strips!")
    return composed


def _load_real_folder_samples(folder: str) -> List[Tuple[np.ndarray, str]]:
    """Load optional real operator handwritten samples from `<folder>/labels.jsonl`."""
    manifest = os.path.join(folder, "labels.jsonl")
    out: List[Tuple[np.ndarray, str]] = []
    if not os.path.isfile(manifest):
        return out
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            lbl = str(rec.get("label") or rec.get("label_text") or "").upper().strip()
            img_p = os.path.join(folder, str(rec.get("image_path") or rec.get("sample_image_path") or ""))
            if lbl and os.path.isfile(img_p):
                im = cv2.imread(img_p)
                if im is not None and im.size > 0:
                    out.append((im, lbl))
    return out


def _build_crnn_model(num_classes: int, seq_len: int):
    import torch.nn as nn

    class OfflineHtrCRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Dropout2d(0.12),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.SiLU(),
                nn.Dropout2d(0.15),
                nn.MaxPool2d((2, 1), (2, 1)),
                nn.Conv2d(128, 160, 3, padding=1), nn.BatchNorm2d(160), nn.SiLU(),
                nn.AdaptiveAvgPool2d((1, seq_len)),
            )
            self.rnn = nn.GRU(160, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.drop = nn.Dropout(0.25)
            self.head = nn.Linear(256, num_classes)

        def forward(self, x):
            f = self.cnn(x).squeeze(2).permute(0, 2, 1)
            seq, _ = self.rnn(f)
            return self.head(self.drop(seq))

    return OfflineHtrCRNN()


def train_htr_task(
    task: str,
    out_dir: str,
    epochs: int = 40,
    batch_size: int = 32,
    num_synth: int = 2400,
    use_emnist: bool = False,
    seed: int = 42,
):
    import torch
    import torch.nn as nn

    rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if task == "digits":
        alphabet = HTR_DIGIT_ALPHABET
        target_h, target_w, seq_len = 32, 128, 32
        out_name = "digit_htr_crnn"
        real_dir = os.path.join("dataset", "handwritten_digits")
        label_pool = [str(rng.choice([rng.randint(1, 9), rng.randint(10, 99), rng.randint(100, 999)])) for _ in range(num_synth)]
    else:
        alphabet = HTR_LINE_ALPHABET
        target_h, target_w, seq_len = 48, 384, 64
        out_name = "htr_line_crnn"
        real_dir = os.path.join("dataset", "handwritten_lines")
        base_phrases = [
            "SARI ROTI TAWAR KUPAS", "SARI ROTI TAWAR DOUBLE SOFT", "SARI ROTI SW COKLAT 49G",
            "SARI ROTI SW KRIM KEJU 49G", "SARI ROTI SOBEK COKLAT KEJU", "SARI ROTI TAWAR GANDUM",
            "SARI ROTI KASUR SUSU 180G", "SARI ROTI KASUR KEJU 180G", "SARI ROTI SISIR MENTEGA",
            "SARI KUE WAFFLE ORI 35G", "SARI KUE DORAYAKI COKLAT", "SARI KUE CHEESE CAKE ORI",
            "SARI KUE BAMKUHEN ORI 45G", "TAWAR KLASIK 360G", "SOBEK COKLAT 214G",
            "KASUR KRIM MESSES 185G", "SW CHOCO BLAST 45G", "SW SRIKAYA MEDAN 49G",
            "ZPR CREAMY KEJU 55G", "ZPR CREAMY CKT 55G", "ROTI BARU COKLAT", "ROTI BARU KEJU",
        ]
        label_pool = [rng.choice(base_phrases) for _ in range(num_synth)]

    char_to_idx = {ch: i + 1 for i, ch in enumerate(alphabet)}
    num_classes = len(alphabet) + 1

    # Combine synthetic handwritten samples + any real operator handwritten crops (oversampled 4x)
    samples: List[Tuple[np.ndarray, str]] = []
    for lbl in label_pool:
        im = _synthesize_handwritten_image(lbl, target_h, target_w, rng)
        samples.append((preprocess_htr_crop(im, target_h, target_w)[0], lbl))

    if task == "digits" and use_emnist:
        emnist_items = _compose_emnist_multidigit_samples(count=max(2000, num_synth), rng=rng)
        for im, lbl in emnist_items:
            samples.append((preprocess_htr_crop(im, target_h, target_w)[0], lbl))

    real_items = _load_real_folder_samples(real_dir)
    for im, lbl in real_items:
        clean_lbl = "".join(c for c in lbl.upper() if c in char_to_idx)
        if clean_lbl:
            x = preprocess_htr_crop(im, target_h, target_w)[0]
            for _ in range(4):
                samples.append((x, clean_lbl))

    rng.shuffle(samples)
    val_n = max(40, int(len(samples) * 0.15))
    val_set = samples[:val_n]
    train_set = samples[val_n:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_crnn_model(num_classes, seq_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=8e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    os.makedirs(out_dir, exist_ok=True)
    pt_path = os.path.join(out_dir, f"{out_name}.pt")
    onnx_path = os.path.join(out_dir, f"{out_name}.onnx")

    best_loss = 1e9
    for ep in range(1, epochs + 1):
        rng.shuffle(train_set)
        model.train()
        losses = []
        for s in range(0, len(train_set), batch_size):
            batch = train_set[s : s + batch_size]
            xb = torch.from_numpy(np.stack([b[0] for b in batch], axis=0)).to(device)
            # Online random pixel shift + noise prevents memorization
            shift_x = rng.randint(-3, 3)
            if shift_x != 0:
                xb = torch.roll(xb, shifts=shift_x, dims=-1)
            xb = torch.clamp(xb + torch.randn_like(xb) * 0.03, -1.0, 1.0)

            tgts, tlens = [], []
            for _, lbl in batch:
                seq = [char_to_idx[c] for c in lbl if c in char_to_idx]
                tgts.extend(seq)
                tlens.append(len(seq))
            tgt_t = torch.tensor(tgts, dtype=torch.long, device=device)
            tlen_t = torch.tensor(tlens, dtype=torch.long, device=device)

            optimizer.zero_grad()
            logits = model(xb)
            lp = logits.log_softmax(dim=-1).permute(1, 0, 2)
            in_lens = torch.full((xb.size(0),), logits.size(1), dtype=torch.long, device=device)
            loss = ctc(lp, tgt_t, in_lens, tlen_t)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                losses.append(float(loss.item()))
        scheduler.step()

        mean_loss = float(np.mean(losses)) if losses else 9.99
        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save({"state_dict": model.state_dict(), "alphabet": alphabet, "loss": best_loss}, pt_path)
        if ep % 5 == 0 or ep == epochs:
            print(f"[{out_name}] Epoch {ep:02d}/{epochs} train_loss={mean_loss:.4f} (best={best_loss:.4f})")

    model.load_state_dict(torch.load(pt_path, map_location="cpu")["state_dict"])
    model.eval().cpu()
    dummy = torch.randn(1, 1, target_h, target_w)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14,
    )
    try:
        import onnx
        if os.path.exists(onnx_path + ".data"):
            m_onnx = onnx.load(onnx_path, load_external_data=True)
            onnx.save_model(m_onnx, onnx_path, save_as_external_data=False)
            os.remove(onnx_path + ".data")
    except Exception:
        pass
    print(f"Exported HTR ONNX -> {onnx_path} (real_samples={len(real_items)}, synth={num_synth})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Offline Hybrid HTR ONNX Models")
    parser.add_argument("--mode", choices=["digits", "lines", "all"], default="all")
    parser.add_argument("--out", default=DEFAULT_HTR_DIR)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--num-synth", type=int, default=2400)
    parser.add_argument("--use-emnist", action="store_true", help="Download real human EMNIST Digits for digit_htr_crnn")
    args = parser.parse_args()

    if args.mode in ("digits", "all"):
        train_htr_task("digits", args.out, epochs=args.epochs, num_synth=args.num_synth, use_emnist=args.use_emnist)
    if args.mode in ("lines", "all"):
        train_htr_task("lines", args.out, epochs=args.epochs, num_synth=args.num_synth, use_emnist=False)
