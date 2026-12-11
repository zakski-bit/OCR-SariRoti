"""
Mini Numeric CRNN / SVTR Calibration Adapter Trainer & Inference Engine.

Uses RapidOCR's pretrained neural sequence encoder (`text_rec.session`) to
extract frame-level character & lookalike probability sequences `(T, F)` from
dot-matrix crops (`orig_clean` and `morph_strong_clahe`), then fine-tunes a
lightweight PyTorch BiGRU + CTC Calibration Adapter (`SVTRCalibrationAdapter`)
on CPU in seconds using operator-verified Form 4T samples.

Why an Adapter CRNN over training a CNN from scratch:
- Random-init CTC CRNNs suffer blank-collapse and need thousands of steps on CPU.
- Pretrained SVTR already segments horizontal digits accurately on Epoch 0, so
  the trainable BiGRU residual adapter focuses 100% on remapping factory-specific
  dot-matrix distortions (`'B'->'8'`, `'O'->'0'`, faint `'3'/'6'`) with zero
  catastrophic forgetting on unseen numbers.
"""

from __future__ import annotations

import datetime
import json
import os
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from dotmatrix_reocr import (
    _get_default_text_rec,
    ctc_prefix_beam_search,
    get_digit_allowed_indices,
    restore_dotmatrix_variants,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "models", "custom_qty_crnn")

DIGITS = "0123456789"
BLANK_IDX = 0
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(DIGITS)}
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(DIGITS)}
NUM_CLASSES = len(DIGITS) + 1  # blank + '0'..'9'

# Fixed SVTR normalized aspect ratio (width ~160 for height 48 -> T=20 CTC steps)
SVTR_MAX_WH_RATIO = 160.0 / 48.0
LOOKALIKE_CHARS = list("BODQSILlZGAETgboizqae+-.:;/|()[]")

_JOB_LOCK = threading.Lock()
_TRAINING_STATUS: Dict[str, Any] = {
    "state": "idle",  # idle | training | completed | error
    "epoch": 0,
    "total_epochs": 0,
    "loss": None,
    "val_exact_acc": None,
    "val_cer": None,
    "message": "Siap melatih model adapter CRNN jika dataset mencukupi.",
    "started_at": None,
    "finished_at": None,
}

_MODEL_CACHE_LOCK = threading.Lock()
_CACHED_MODELS: Dict[str, Tuple[int, "SVTRCalibrationAdapter", Dict[str, Any]]] = {}


def _get_svtr_feature_indices(text_rec: Any) -> List[int]:
    """
    Build deterministic feature index mapping over RapidOCR character vocab:
    `[blank (0), '0'..'9' (1..10), lookalike glyphs...]`.
    """
    chars = list(getattr(getattr(text_rec, "postprocess_op", None), "character", []) or [])
    if not chars:
        raise ValueError("RapidOCR text_rec character table unavailable")
    digit_idxs = get_digit_allowed_indices(chars)  # len == 11
    extra_idxs = [chars.index(c) for c in LOOKALIKE_CHARS if c in chars and chars.index(c) not in digit_idxs]
    return digit_idxs + extra_idxs


def extract_svtr_feature_batch(
    images_bgr: List[np.ndarray],
    text_rec: Any = None,
) -> Tuple[np.ndarray, List[int]]:
    """
    Run frozen RapidOCR SVTR encoder in batch and return compact sequence tensor
    `(B, T, F)` where `[:, :, :11]` are `[blank, '0'..'9']` probs, followed by
    lookalike glyph probs and `other_mass`.
    """
    rec = text_rec if text_rec is not None else _get_default_text_rec()
    if rec is None:
        raise RuntimeError("Local RapidOCR text_rec engine is unavailable")

    feat_idxs = _get_svtr_feature_indices(rec)
    norm_list = [rec.resize_norm_img(im, SVTR_MAX_WH_RATIO)[np.newaxis, :] for im in images_bgr]
    batch = np.concatenate(norm_list, axis=0)
    raw_out = rec.session(batch)
    preds = raw_out[0] if isinstance(raw_out, (list, tuple)) else raw_out
    if preds.ndim == 2:
        preds = preds[np.newaxis, :, :]  # (B, T, 6625)

    sel = preds[:, :, feat_idxs]
    other = np.clip(1.0 - sel.sum(axis=-1, keepdims=True), 0.0, 1.0)
    feats = np.concatenate([sel, other], axis=-1).astype(np.float32)
    return feats, feat_idxs


class SVTRCalibrationAdapter(nn.Module):
    """
    Trainable Bidirectional GRU + Residual CTC Head over frozen SVTR features.
    Starts near baseline RapidOCR accuracy at Epoch 0 (`delta` initialized to 0),
    then learns printer-specific dot-matrix corrections (`BO->80`, `B2->62`, etc.).
    """

    def __init__(self, feat_dim: int, hidden_size: int = 40, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.hidden_size = int(hidden_size)
        self.dropout = nn.Dropout(0.18)
        self.rnn = nn.GRU(
            input_size=self.feat_dim,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(self.hidden_size * 2 + self.feat_dim, num_classes)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
            # Warm residual weight aligned with [blank, '0'..'9'] inputs
            for k in range(num_classes):
                self.head.weight[k, self.hidden_size * 2 + k] = 3.5

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        base_log = torch.log(torch.clamp(feats[:, :, :NUM_CLASSES], 1e-5, 1.0))
        ctx, _ = self.rnn(self.dropout(feats))
        delta = self.head(torch.cat([ctx, feats], dim=-1))
        return base_log + 0.65 * delta


def _augment_bgr_cell(img_bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Create realistic ribbon contrast, dot erosion/closing, and jitter variation."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    tx = rng.randint(-2, 2)
    ty = rng.randint(-1, 1)
    if tx != 0 or ty != 0:
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

    alpha = rng.uniform(0.84, 1.18)
    beta = rng.uniform(-16.0, 16.0)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return out


def _generate_synthetic_dotmatrix_anchors(count: int, rng: random.Random) -> List[Tuple[np.ndarray, str]]:
    """
    Generate diverse 1-to-3 digit dot-matrix and solid numeric patches covering `'0'..'9'`
    so few-shot fine-tuning never suffers catastrophic forgetting of rare digits.
    """
    anchors: List[Tuple[np.ndarray, str]] = []
    fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX]
    hard_confusions = ["69", "89", "80", "66", "68", "55", "95", "65", "79", "73", "35", "58"]
    for i in range(count):
        if i < 10:
            label = str(i)
        elif i < 10 + len(hard_confusions):
            label = hard_confusions[i - 10]
        elif rng.random() < 0.22:
            label = str(rng.randint(1, 9))
        elif rng.random() < 0.85:
            label = str(rng.randint(10, 99))
        else:
            label = str(rng.randint(100, 399))

        h, w = 36, 96
        bg = rng.randint(218, 245)
        canvas = np.full((h, w), bg, dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)

        font = fonts[i % len(fonts)]
        fscale = rng.uniform(0.70, 0.88) if font != cv2.FONT_HERSHEY_PLAIN else rng.uniform(1.3, 1.65)
        thick = 2 if font != cv2.FONT_HERSHEY_PLAIN else 1
        (tw, th), _ = cv2.getTextSize(label, font, fscale, thick)
        org_x = max(6, min(w - tw - 6, (w - tw) // 2 + rng.randint(-3, 3)))
        org_y = max(th + 3, min(h - 3, (h + th) // 2 + rng.randint(-1, 1)))
        cv2.putText(mask, label, (org_x, org_y), font, fscale, 255, thick, cv2.LINE_AA)

        ink = rng.randint(28, 105)
        ys, xs = np.where(mask > 70)
        step = 2 if (i % 3 != 0) else 1
        for py, px in zip(ys, xs):
            if step == 1 or ((py % step == 0) and (px % step == 0)):
                canvas[int(py), int(px)] = ink

        anchors.append((cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), label))
    return anchors


def _decode_ctc_logits(logits_row: torch.Tensor) -> Tuple[str, float]:
    """Greedy CTC decode `(T, 11)` into digit string and mean emitted confidence."""
    probs = torch.softmax(logits_row, dim=-1)
    max_probs, best_ids = torch.max(probs, dim=-1)

    chars: List[str] = []
    char_confs: List[float] = []
    prev_idx = BLANK_IDX
    for t in range(best_ids.size(0)):
        idx = int(best_ids[t].item())
        p = float(max_probs[t].item())
        if idx != BLANK_IDX and idx != prev_idx:
            ch = IDX_TO_CHAR.get(idx)
            if ch:
                chars.append(ch)
                char_confs.append(p)
        prev_idx = idx

    if not chars:
        return "", 0.0
    return "".join(chars), round(float(np.mean(char_confs)), 4)


def _encode_target_sequences(labels: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
    encoded: List[int] = []
    lengths: List[int] = []
    for lbl in labels:
        seq = [CHAR_TO_IDX[ch] for ch in lbl if ch in CHAR_TO_IDX]
        encoded.extend(seq)
        lengths.append(len(seq))
    return torch.tensor(encoded, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def _load_real_labeled_records(
    samples: List[Dict[str, Any]],
    dataset_dir: Optional[str] = None,
) -> List[Tuple[np.ndarray, str, str]]:
    """Resolve and load valid BGR `(img, digit_label, doc_id)` tuples from sample dicts."""
    ds_dir = dataset_dir or os.path.join(BASE_DIR, "dataset", "self_learning")
    loaded: List[Tuple[np.ndarray, str, str]] = []
    for idx, s in enumerate(samples):
        lbl = "".join(ch for ch in str(s.get("label_text") or s.get("qty_value") or "") if ch.isdigit())
        if not lbl or len(lbl) > 6:
            continue

        rel = str(s.get("sample_image_path") or "")
        candidates = []
        if dataset_dir and rel:
            candidates.append(os.path.join(dataset_dir, rel))
        if s.get("sample_image_abs"):
            candidates.append(str(s["sample_image_abs"]))
        if rel:
            candidates.append(os.path.join(ds_dir, rel))

        img_path = next((p for p in candidates if p and os.path.isfile(p)), "")
        if not img_path:
            continue
        img = cv2.imread(img_path)
        if img is None or img.size == 0:
            continue
        doc_id = str(s.get("doc_id") or f"doc_{idx}")
        loaded.append((img, lbl, doc_id))
    return loaded


def _load_real_labeled_crops(
    samples: List[Dict[str, Any]],
    dataset_dir: Optional[str] = None,
) -> List[Tuple[np.ndarray, str]]:
    """Resolve and load valid BGR `(img, digit_label)` pairs from sample dicts."""
    return [(img, lbl) for img, lbl, _ in _load_real_labeled_records(samples, dataset_dir=dataset_dir)]


def split_records_by_doc_group(
    records: List[Any],
    get_doc_id: Callable[[Any], str],
    seed: int = 42,
    val_ratio: float = 0.18,
    test_ratio: float = 0.18,
) -> Tuple[List[Any], List[Any], List[Any], str]:
    """
    Partition records by document group (`doc_id`) into Train / Val / Test so rows
    from the same sheet (or degraded copies of the same crop) never leak across splits.
    Falls back cleanly to row-level split if fewer than 4 distinct documents exist.
    """
    rng = random.Random(seed)
    distinct_docs = sorted({str(get_doc_id(r)) for r in records})
    if len(distinct_docs) >= 4:
        rng.shuffle(distinct_docs)
        n_docs = len(distinct_docs)
        n_test = max(1, int(round(n_docs * test_ratio)))
        n_val = max(1, int(round(n_docs * val_ratio)))
        while (n_docs - n_test - n_val) < 2 and (n_test > 1 or n_val > 1):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
        test_docs = set(distinct_docs[:n_test])
        val_docs = set(distinct_docs[n_test : n_test + n_val])
        train_set = [r for r in records if str(get_doc_id(r)) not in test_docs and str(get_doc_id(r)) not in val_docs]
        val_set = [r for r in records if str(get_doc_id(r)) in val_docs]
        test_set = [r for r in records if str(get_doc_id(r)) in test_docs]
        if train_set and val_set and test_set:
            return train_set, val_set, test_set, "doc_group_split"

    indices = list(range(len(records)))
    rng.shuffle(indices)
    val_count = max(2, int(round(len(records) * 0.2))) if len(records) >= 10 else max(1, len(records) // 5)
    val_count = min(val_count, max(1, len(records) - 1))
    val_idx = set(indices[:val_count])
    train_set = [records[i] for i in range(len(records)) if i not in val_idx]
    val_set = [records[i] for i in range(len(records)) if i in val_idx]
    return train_set, val_set, [], "row_split"


def get_model_meta(model_dir: Optional[str] = None) -> Dict[str, Any]:
    """Return persisted metadata for the custom fine-tuned adapter if trained."""
    m_dir = model_dir or DEFAULT_MODEL_DIR
    meta_path = os.path.join(m_dir, "model_meta.json")
    ckpt_path = os.path.join(m_dir, "digit_crnn_best.pt")
    if not os.path.isfile(meta_path):
        return {
            "exists": False,
            "active": False,
            "val_exact_acc": None,
            "val_cer": None,
            "num_samples": 0,
            "trained_at": None,
        }
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["exists"] = os.path.isfile(ckpt_path)
        if not meta["exists"]:
            meta["active"] = False
        return meta
    except Exception:
        return {"exists": False, "active": False}


def toggle_custom_model_active(active: bool, model_dir: Optional[str] = None) -> Dict[str, Any]:
    """Enable or disable the custom fine-tuned adapter in Stage-2 Re-OCR."""
    m_dir = model_dir or DEFAULT_MODEL_DIR
    meta_path = os.path.join(m_dir, "model_meta.json")
    ckpt_path = os.path.join(m_dir, "digit_crnn_best.pt")
    if not os.path.isfile(meta_path) or not os.path.isfile(ckpt_path):
        raise FileNotFoundError("Model custom Mini-CRNN belum dilatih.")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["active"] = bool(active)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with _MODEL_CACHE_LOCK:
        _CACHED_MODELS.pop(os.path.abspath(m_dir), None)
    return meta


def fine_tune_digit_model(
    samples: List[Dict[str, Any]],
    model_dir: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    epochs: int = 35,
    min_samples: int = 10,
    use_synthetic_anchor: bool = True,
    seed: int = 42,
    text_rec: Any = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Fine-tune `SVTRCalibrationAdapter` locally on CPU using collected real operator
    crops (plus dot-matrix restoration views) and held-out real validation split.
    """
    from ocr_engine import calculate_cer

    t_start = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    real_records = _load_real_labeled_records(samples, dataset_dir=dataset_dir)
    if len(real_records) < min_samples:
        raise ValueError(
            f"Sampel terlabel belum cukup ({len(real_records)}/{min_samples} minimal). "
            "Lakukan verifikasi atau koreksi Qty di tabel QC terlebih dahulu."
        )

    rec = text_rec if text_rec is not None else _get_default_text_rec()
    if rec is None:
        raise RuntimeError("Local RapidOCR text_rec engine is required for adapter training")

    m_dir = model_dir or DEFAULT_MODEL_DIR
    os.makedirs(m_dir, exist_ok=True)

    # Zero-leakage Train / Val / Test partition grouped by document ID
    train_real_recs, val_real_recs, test_real_recs, split_mode = split_records_by_doc_group(
        real_records, get_doc_id=lambda r: r[2], seed=seed
    )
    train_real = [(im, lbl) for im, lbl, _ in train_real_recs]
    val_real = [(im, lbl) for im, lbl, _ in val_real_recs]
    test_real = [(im, lbl) for im, lbl, _ in test_real_recs]

    # Expand each real crop with complementary dot-matrix restorations + targeted rare-digit oversampling
    train_imgs: List[np.ndarray] = []
    train_lbls: List[str] = []
    for img, lbl in train_real:
        vmap = dict(restore_dotmatrix_variants(img))
        for view_key in ("orig_clean", "morph_light", "morph_strong_clahe"):
            v_img = vmap.get(view_key, img)
            train_imgs.append(v_img)
            train_lbls.append(lbl)
        train_imgs.append(_augment_bgr_cell(vmap.get("morph_strong_clahe", img), rng))
        train_lbls.append(lbl)
        # Mildly oversample harder/underrepresented digits ('0', '5', '8', '9')
        if any(d in lbl for d in ("0", "5", "8", "9")):
            train_imgs.append(_augment_bgr_cell(img, rng))
            train_lbls.append(lbl)

    if use_synthetic_anchor:
        anchor_items = _generate_synthetic_dotmatrix_anchors(48, rng)
        for a_img, a_lbl in anchor_items:
            vmap = dict(restore_dotmatrix_variants(a_img))
            train_imgs.append(vmap.get("morph_strong_clahe", a_img))
            train_lbls.append(a_lbl)

    # Extract frozen SVTR sequence features ONCE in batch -> fast training loop!
    train_feats_np, feat_idxs = extract_svtr_feature_batch(train_imgs, text_rec=rec)

    val_imgs = [dict(restore_dotmatrix_variants(img)).get("morph_strong_clahe", img) for img, _ in val_real]
    val_lbls = [lbl for _, lbl in val_real]
    val_feats_np, _ = extract_svtr_feature_batch(val_imgs, text_rec=rec)

    X_train = torch.from_numpy(train_feats_np)
    X_val = torch.from_numpy(val_feats_np)

    feat_dim = X_train.size(-1)
    model = SVTRCalibrationAdapter(feat_dim=feat_dim, hidden_size=40)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=8e-4)
    epochs = max(8, int(epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-4)
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)

    best_score = -1.0
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    best_val_acc = 0.0
    best_val_cer = 1.0
    final_loss = 9.99
    history = []

    batch_size = 32
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(X_train.size(0))
        batch_losses = []
        for s in range(0, X_train.size(0), batch_size):
            b_idx = perm[s : s + batch_size]
            xb = X_train[b_idx]
            lbls = [train_lbls[i] for i in b_idx.tolist()]
            targets, target_lens = _encode_target_sequences(lbls)

            optimizer.zero_grad()
            logits = model(xb)
            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)
            in_lens = torch.full((xb.size(0),), logits.size(1), dtype=torch.long)

            loss = ctc_loss_fn(log_probs, targets, in_lens, target_lens)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                batch_losses.append(float(loss.item()))

        scheduler.step()
        final_loss = float(np.mean(batch_losses)) if batch_losses else final_loss

        model.eval()
        with torch.no_grad():
            v_logits = model(X_val)
            exact_hits = 0
            cer_sum = 0.0
            for idx, gt_lbl in enumerate(val_lbls):
                pred_txt, _ = _decode_ctc_logits(v_logits[idx])
                if pred_txt == gt_lbl:
                    exact_hits += 1
                cer_sum += calculate_cer(gt_lbl, pred_txt)

            val_acc = round(exact_hits / float(max(1, len(val_lbls))), 4)
            val_cer = round(cer_sum / float(max(1, len(val_lbls))), 4)

        composite = val_acc - 0.1 * val_cer - 0.01 * min(final_loss, 5.0)
        if composite > best_score:
            best_score = composite
            best_val_acc = val_acc
            best_val_cer = val_cer
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        ep_rec = {
            "epoch": epoch,
            "loss": round(final_loss, 4),
            "val_exact_acc": val_acc,
            "val_cer": val_cer,
        }
        history.append(ep_rec)
        if progress_cb and (epoch % 5 == 0 or epoch == epochs):
            progress_cb({
                "state": "training",
                "epoch": epoch,
                "total_epochs": epochs,
                "loss": round(final_loss, 4),
                "val_exact_acc": val_acc,
                "val_cer": val_cer,
                "message": f"Melatih epoch {epoch}/{epochs} (loss={final_loss:.3f}, val_acc={val_acc:.0%})...",
            })

    model.load_state_dict(best_state)
    model.eval()

    def _eval_split(split_pairs: List[Tuple[np.ndarray, str]]) -> Dict[str, Any]:
        if not split_pairs:
            return {"exact_acc": None, "cer": None, "high_conf_precision": None, "confusions": []}
        s_imgs = [dict(restore_dotmatrix_variants(im)).get("morph_strong_clahe", im) for im, _ in split_pairs]
        s_lbls = [lb for _, lb in split_pairs]
        s_feats, _ = extract_svtr_feature_batch(s_imgs, text_rec=rec)
        hits = 0
        cer_sum = 0.0
        hi_total = 0
        hi_hits = 0
        conf_counts: Dict[Tuple[str, str], int] = {}
        with torch.no_grad():
            s_logits = model(torch.from_numpy(s_feats))
            for idx, gt_lbl in enumerate(s_lbls):
                pred_txt, pred_conf = _decode_ctc_logits(s_logits[idx])
                is_hit = pred_txt == gt_lbl
                if is_hit:
                    hits += 1
                else:
                    conf_counts[(gt_lbl, pred_txt)] = conf_counts.get((gt_lbl, pred_txt), 0) + 1
                if pred_conf >= 0.86:
                    hi_total += 1
                    if is_hit:
                        hi_hits += 1
                cer_sum += calculate_cer(gt_lbl, pred_txt)
        n = float(len(s_lbls))
        top_c = [
            {"gt": k[0], "pred": k[1], "count": v}
            for k, v in sorted(conf_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
        ]
        return {
            "exact_acc": round(hits / n, 4),
            "cer": round(cer_sum / n, 4),
            "high_conf_precision": round(hi_hits / float(hi_total), 4) if hi_total > 0 else None,
            "confusions": top_c,
        }

    train_eval = _eval_split(train_real)
    val_eval = _eval_split(val_real)
    test_eval = _eval_split(test_real)
    heldout_hi_prec = test_eval["high_conf_precision"] if test_eval["high_conf_precision"] is not None else val_eval["high_conf_precision"]

    ckpt_path = os.path.join(m_dir, "digit_crnn_best.pt")
    torch.save(
        {
            "state_dict": best_state,
            "feat_dim": feat_dim,
            "hidden_size": 40,
            "num_classes": NUM_CLASSES,
            "feat_idxs": feat_idxs,
        },
        ckpt_path,
    )

    is_active = best_val_acc >= 0.50 or best_val_cer <= 0.45
    duration_sec = round(time.time() - t_start, 2)
    meta = {
        "status": "completed",
        "active": bool(is_active),
        "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "split_mode": split_mode,
        "num_samples": len(real_records),
        "train_count": len(train_real),
        "val_count": len(val_real),
        "test_count": len(test_real),
        "epochs": epochs,
        "final_loss": round(final_loss, 4),
        "train_exact_acc": train_eval["exact_acc"],
        "train_cer": train_eval["cer"],
        "val_exact_acc": best_val_acc,
        "val_cer": best_val_cer,
        "test_exact_acc": test_eval["exact_acc"],
        "test_cer": test_eval["cer"],
        "high_conf_precision": heldout_hi_prec,
        "top_confusions": (test_eval["confusions"] or val_eval["confusions"]),
        "duration_sec": duration_sec,
        "backend": "PyTorch-SVTR-Adapter-CRNN-CPU",
        "history": history[-8:],
    }
    meta_path = os.path.join(m_dir, "model_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with _MODEL_CACHE_LOCK:
        _CACHED_MODELS.pop(os.path.abspath(m_dir), None)

    return meta


def _load_active_custom_crnn(
    model_dir: Optional[str] = None,
    require_active: bool = True,
) -> Optional[Tuple[SVTRCalibrationAdapter, Dict[str, Any]]]:
    """Thread-safe mtime-cached loader for trained SVTR adapter checkpoints."""
    m_dir = os.path.abspath(model_dir or DEFAULT_MODEL_DIR)
    ckpt_path = os.path.join(m_dir, "digit_crnn_best.pt")
    meta_path = os.path.join(m_dir, "model_meta.json")

    if not os.path.isfile(ckpt_path) or not os.path.isfile(meta_path):
        return None

    try:
        meta_stat = os.stat(meta_path).st_mtime_ns
        ckpt_stat = os.stat(ckpt_path).st_mtime_ns
        sig = meta_stat ^ ckpt_stat

        with _MODEL_CACHE_LOCK:
            cached = _CACHED_MODELS.get(m_dir)
            if cached and cached[0] == sig:
                if require_active and not cached[2].get("active", False):
                    return None
                return cached[1], cached[2]

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if require_active and not meta.get("active", False):
            return None

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = SVTRCalibrationAdapter(
            feat_dim=int(payload["feat_dim"]),
            hidden_size=int(payload.get("hidden_size", 40)),
        )
        model.load_state_dict(payload["state_dict"])
        model.eval()

        with _MODEL_CACHE_LOCK:
            _CACHED_MODELS[m_dir] = (sig, model, meta)
        return model, meta
    except Exception:
        return None


def predict_with_custom_crnn(
    cell_img: np.ndarray,
    model_dir: Optional[str] = None,
    require_active: bool = True,
    text_rec: Any = None,
    precomputed_svtr_preds: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Run Stage-2 inference with the fine-tuned SVTR adapter (reuses SVTR preds when supplied)."""
    loaded = _load_active_custom_crnn(model_dir=model_dir, require_active=require_active)
    if loaded is None:
        return None
    model, meta = loaded

    rec = text_rec if text_rec is not None else _get_default_text_rec()
    if rec is None:
        return None

    if precomputed_svtr_preds is not None and precomputed_svtr_preds.ndim == 3 and precomputed_svtr_preds.shape[0] > 0:
        feat_idxs = _get_svtr_feature_indices(rec)
        sel = precomputed_svtr_preds[:, :, feat_idxs]
        other = np.clip(1.0 - sel.sum(axis=-1, keepdims=True), 0.0, 1.0)
        feats_np = np.concatenate([sel, other], axis=-1).astype(np.float32)
    else:
        vmap = dict(restore_dotmatrix_variants(cell_img))
        views = [
            vmap.get("morph_strong_clahe", cell_img),
            vmap.get("orig_clean", cell_img),
        ]
        feats_np, _ = extract_svtr_feature_batch(views, text_rec=rec)
    x_t = torch.from_numpy(feats_np)
    with torch.no_grad():
        logits = model(x_t)

    # Priority 3: Decode Top-3 hypotheses via exact CTC Prefix Beam Search
    best_txt, best_conf = "", 0.0
    best_beam: List[Tuple[str, float]] = []
    for i in range(logits.size(0)):
        probs_np = torch.softmax(logits[i], dim=-1).cpu().numpy()
        hyps = ctc_prefix_beam_search(probs_np, blank_idx=BLANK_IDX, beam_width=6, top_k=3)
        if hyps and hyps[0][1] > best_conf:
            best_txt, best_conf = hyps[0]
            best_beam = hyps

    val = int(best_txt) if best_txt and len(best_txt) <= 5 and int(best_txt) > 0 else None
    return {
        "value": val,
        "digit_text": best_txt,
        "conf": best_conf,
        "beam_top_k": best_beam,
        "val_exact_acc": meta.get("val_exact_acc"),
    }


def get_training_job_status(model_dir: Optional[str] = None) -> Dict[str, Any]:
    with _JOB_LOCK:
        st = dict(_TRAINING_STATUS)
    st["model_meta"] = get_model_meta(model_dir=model_dir)
    return st


def start_background_training(
    samples_loader: Callable[[], List[Dict[str, Any]]],
    model_dir: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    epochs: int = 35,
    min_samples: int = 10,
) -> Dict[str, Any]:
    """Launch non-blocking background training thread for Web UI responsiveness."""
    with _JOB_LOCK:
        if _TRAINING_STATUS["state"] == "training":
            return dict(_TRAINING_STATUS)
        _TRAINING_STATUS.update({
            "state": "training",
            "epoch": 0,
            "total_epochs": epochs,
            "loss": None,
            "val_exact_acc": None,
            "val_cer": None,
            "message": "Mengekstrak fitur SVTR dan melatih adapter Mini-CRNN...",
            "started_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": None,
        })

    def _worker():
        def _on_prog(info: Dict[str, Any]):
            with _JOB_LOCK:
                _TRAINING_STATUS.update(info)

        try:
            samples = samples_loader()
            res = fine_tune_digit_model(
                samples=samples,
                model_dir=model_dir,
                dataset_dir=dataset_dir,
                epochs=epochs,
                min_samples=min_samples,
                progress_cb=_on_prog,
            )
            with _JOB_LOCK:
                _TRAINING_STATUS.update({
                    "state": "completed",
                    "epoch": epochs,
                    "total_epochs": epochs,
                    "loss": res["final_loss"],
                    "val_exact_acc": res["val_exact_acc"],
                    "val_cer": res["val_cer"],
                    "message": (
                        f"Selesai dalam {res['duration_sec']}s! "
                        f"Val Exact Acc: {res['val_exact_acc']:.0%} (CER: {res['val_cer']:.2%})"
                    ),
                    "finished_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
        except Exception as exc:
            with _JOB_LOCK:
                _TRAINING_STATUS.update({
                    "state": "error",
                    "message": str(exc),
                    "finished_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return get_training_job_status(model_dir=model_dir)
