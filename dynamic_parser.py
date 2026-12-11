"""
Dynamic Slope-Aware & Column-Separated Table Parser for Dot-Matrix Receipts (Form 4T).
Handles:
1. Table skew/slope estimation across columns (handles handheld tilt & mild keystone).
2. Column X-band detection (PLU, NAMA BARANG, QTY, KONVERSI, BATCH/KETERANGAN).
3. Pitch-adaptive row clustering & multi-row split/quarantine detection.
4. Field-separated parsing with ZERO silent guessing (never fills qty=1 when missing).
5. PLU <-> Product Name cross-validation & receipt TOTAL reconciliation.
"""

import re
import statistics
from typing import List, Dict, Any, Optional, Tuple
from catalog_matcher import match_product_catalog, calculate_similarity, normalize_dotmatrix_text
from database import INITIAL_CATALOG_SEED

_PRODUCT_START_RE = re.compile(r'(?:SARI|SAR1|BARI)\s*(?:ROTI|ROT1|KUE)', re.IGNORECASE)
_CLIPPED_PRODUCT_RE = re.compile(
    r'(?:TAWAR|TAWNR|TAWARM|ROTI\s*T|SOBEK|SOBBK|KASUR|ASUR|SISIR|WAFFLE|FLE\s*ORI|FLEORI|'
    r'DORAYAKI|MARTABAK|BAMKUH|CHEESE\s*CAKE|COKLAT|COKELAT|KEJU|SRIKAYA|GANDUM|CREAMY|CHOCO|'
    r'MILKY|MILKSOFT|MSOFT|MIESSES|MESSES|STRAWB|STRAW|BLAST|DOUBLE\s*SOFT|KLASIK|LASIK|'
    r'KUPAS|ZUPERCRM|ZUFER|ZPR|SPECIAL|SPC\s*JUMBO|DUO)'
    r'|\d{2,3}[GO0S]\s*[;:,]?\s*(?:BAG|EAG|BA|PCS)',
    re.IGNORECASE,
)
_HEADER_KEYWORDS = (
    "FORM 4T", "NOMOR", "NAMA WH", "NAMA.WH", "TGL", "TELEPON",
    "JAMCETAK", "JAM CETAK", "JAM COTAK", "NAMA BARANG", "NAMABARANG",
    "HALAMAN", "SAT QTY", "KONVERSI", "<ONVERSI", "EXP DATE", "NO BATCH", "NO EATCH",
    "EST RP MUSNAH", "ESTRP MJSNAH", "KETERANGAN", "RIKAOBLA"
)


def _normalize_digit_noise(token: str) -> Tuple[Optional[int], bool, str]:
    """
    Attempts to normalize noisy dot-matrix numeral tokens (e.g. 'BO' -> 80, 'O5' -> 5, '1-' -> 1).
    Returns (parsed_int_or_None, was_ambiguous, clean_note).
    """
    t = token.strip().upper()
    if not t:
        return None, True, "kosong"
    if re.fullmatch(r'\d{1,4}', t):
        val = int(t)
        return (val if val > 0 else None), False, "numerik"

    # Trailing hyphen/dot/plus often means struck/noisy dot-matrix digit
    stripped = re.sub(r'[-+.,:;]+$', '', t)
    if stripped and re.fullmatch(r'\d{1,4}', stripped):
        val = int(stripped)
        return (val if val > 0 else None), True, f"tanda baca di '{token}'"

    # Common OCR letter-to-digit dot-matrix confusions ONLY in Qty column
    trans = t.translate(str.maketrans({"B": "8", "O": "0", "D": "0", "Q": "0", "S": "5", "I": "1", "L": "1", "Z": "2"}))
    trans_clean = re.sub(r'[^0-9]', '', trans)
    if trans_clean and 1 <= len(trans_clean) <= 4:
        val = int(trans_clean)
        if val > 0:
            return val, True, f"karakter non-digit '{token}' (kandidat {val})"

    return None, True, f"tidak valid '{token}'"


def _enrich_boxes(ocr_boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    enriched = []
    for b in ocr_boxes:
        box = b["box"]  # [ymin, xmin, ymax, xmax]
        yc = b.get("yc", (box[0] + box[2]) / 2.0)
        xc = b.get("xc", (box[1] + box[3]) / 2.0)
        h = max(1.0, box[2] - box[0])
        enriched.append({
            "box": box,
            "text": str(b.get("text", "")).strip(),
            "conf": float(b.get("conf", 0.99)),
            "yc": yc,
            "xc": xc,
            "xmin": box[1],
            "xmax": box[3],
            "ymin": box[0],
            "ymax": box[2],
            "h": h,
        })
    return enriched


def compute_table_geometry(ocr_boxes: List[Dict[str, Any]], img_width: int = 768) -> Dict[str, Any]:
    """
    Computes table slope (top & bottom interpolation) and vertical row pitch
    using left product anchors and right batch/header anchors.
    """
    boxes = _enrich_boxes(ocr_boxes)
    if not boxes:
        return {"slope_top": 0.0, "slope_bottom": 0.0, "x_ref": 0.0, "y_top": 0.0, "y_bot": 1000.0, "pitch": 20.0}

    # Left-side product lines ordered top-to-bottom
    prod_boxes = sorted(
        [b for b in boxes if b["xc"] < img_width * 0.50 and _PRODUCT_START_RE.search(b["text"])],
        key=lambda x: x["yc"]
    )
    batch_boxes = sorted(
        [b for b in boxes if b["xc"] > img_width * 0.68 and ("PRG" in b["text"].upper() or "/202" in b["text"])],
        key=lambda x: x["yc"]
    )

    # Estimate vertical row pitch from consecutive product rows
    pitch = 20.0
    if len(prod_boxes) >= 3:
        diffs = [prod_boxes[i + 1]["yc"] - prod_boxes[i]["yc"] for i in range(len(prod_boxes) - 1)]
        valid_diffs = [d for d in diffs if 8.0 <= d <= 120.0]
        if valid_diffs:
            pitch = float(statistics.median(valid_diffs))
    elif len(boxes) >= 4:
        heights = [b["h"] for b in boxes if b["h"] >= 8.0]
        if heights:
            pitch = float(statistics.median(heights)) * 1.4

    # Estimate horizontal slope top & bottom using paired left-right anchors
    slope_top = 0.0
    slope_bottom = 0.0
    x_ref = statistics.median([b["xc"] for b in prod_boxes]) if prod_boxes else img_width * 0.2
    y_top = prod_boxes[0]["yc"] if prod_boxes else min(b["yc"] for b in boxes)
    y_bot = prod_boxes[-1]["yc"] if prod_boxes else max(b["yc"] for b in boxes)

    if len(prod_boxes) >= 2 and len(batch_boxes) >= 2:
        # Pair top row and bottom row if count similarity is close
        if abs(len(prod_boxes) - len(batch_boxes)) <= 3:
            k_top = min(3, len(prod_boxes), len(batch_boxes))
            top_slopes = []
            for i in range(k_top):
                dx = batch_boxes[i]["xc"] - prod_boxes[i]["xc"]
                if abs(dx) > 100:
                    s = (batch_boxes[i]["yc"] - prod_boxes[i]["yc"]) / dx
                    if abs(s) < 0.15:
                        top_slopes.append(s)
            if top_slopes:
                slope_top = float(statistics.median(top_slopes))

            bot_slopes = []
            for i in range(1, min(4, len(prod_boxes), len(batch_boxes)) + 1):
                dx = batch_boxes[-i]["xc"] - prod_boxes[-i]["xc"]
                if abs(dx) > 100:
                    s = (batch_boxes[-i]["yc"] - prod_boxes[-i]["yc"]) / dx
                    if abs(s) < 0.15:
                        bot_slopes.append(s)
            if bot_slopes:
                slope_bottom = float(statistics.median(bot_slopes))
        else:
            # Nearest-angle matching fallback
            s_list = []
            for pb in prod_boxes:
                best_bb = min(batch_boxes, key=lambda bb: abs(bb["yc"] - pb["yc"]))
                dx = best_bb["xc"] - pb["xc"]
                if abs(dx) > 100 and abs(best_bb["yc"] - pb["yc"]) < img_width * 0.06:
                    s_list.append((best_bb["yc"] - pb["yc"]) / dx)
            if s_list:
                slope_top = slope_bottom = float(statistics.median(s_list))
    else:
        # Try header anchors ('QTY' vs 'NAMA BARANG') if batch rows are missing
        hdr_name = next((b for b in boxes if "NAMABARANG" in b["text"].upper() or "NAMA BARANG" in b["text"].upper()), None)
        hdr_qty = next((b for b in boxes if re.search(r'\bQTY\b', b["text"].upper())), None)
        if hdr_name and hdr_qty and abs(hdr_qty["xc"] - hdr_name["xc"]) > 100:
            s = (hdr_qty["yc"] - hdr_name["yc"]) / (hdr_qty["xc"] - hdr_name["xc"])
            if abs(s) < 0.15:
                slope_top = slope_bottom = float(s)

    return {
        "slope_top": slope_top,
        "slope_bottom": slope_bottom,
        "x_ref": float(x_ref),
        "y_top": float(y_top),
        "y_bot": float(max(y_bot, y_top + 1.0)),
        "pitch": float(pitch),
    }


def estimate_table_slope(ocr_boxes: List[Dict[str, Any]], img_width: int = 768) -> float:
    """Returns average estimated horizontal table slope (dy/dx)."""
    geom = compute_table_geometry(ocr_boxes, img_width=img_width)
    return (geom["slope_top"] + geom["slope_bottom"]) / 2.0


def _slope_at_y(y: float, geom: Dict[str, Any]) -> float:
    y_top, y_bot = geom["y_top"], geom["y_bot"]
    if y_bot <= y_top + 1.0:
        return geom["slope_top"]
    t = max(0.0, min(1.0, (y - y_top) / (y_bot - y_top)))
    return geom["slope_top"] * (1.0 - t) + geom["slope_bottom"] * t


def detect_column_bands(ocr_boxes: List[Dict[str, Any]], img_width: int = 768) -> Dict[str, Any]:
    """
    Detects horizontal X boundaries for PLU, NAMA BARANG, QTY, KONVERSI, and BATCH columns
    from header labels and data distributions, tracking perspective X-drift from top to bottom.
    """
    boxes = _enrich_boxes(ocr_boxes)
    if not boxes:
        return {
            "has_plu_col": True,
            "plu": (0, img_width * 0.14),
            "name": (img_width * 0.10, img_width * 0.55),
            "qty": (img_width * 0.55, img_width * 0.78),
            "konv": (img_width * 0.78, img_width * 0.88),
            "batch": (img_width * 0.85, img_width),
            "x_drift": 0.0,
            "y_top": 0.0,
            "y_bot": 1000.0,
        }

    # Track slight top->bottom X drift using batch or rightmost anchors
    batch_boxes = sorted(
        [b for b in boxes if b["xc"] > img_width * 0.68 and ("PRG" in b["text"].upper() or "/202" in b["text"])],
        key=lambda x: x["yc"]
    )
    y_top = min(b["yc"] for b in boxes)
    y_bot = max(b["yc"] for b in boxes)
    x_drift = 0.0  # dx / dy
    if len(batch_boxes) >= 4 and (batch_boxes[-1]["yc"] - batch_boxes[0]["yc"]) > 100:
        dx = batch_boxes[-1]["xmin"] - batch_boxes[0]["xmin"]
        dy = batch_boxes[-1]["yc"] - batch_boxes[0]["yc"]
        if abs(dx / dy) < 0.15:
            x_drift = float(dx / dy)
            y_top = batch_boxes[0]["yc"]

    # Check if PLU column is printed (6-digit codes on the far left)
    plu_boxes = [b for b in boxes if b["xc"] < img_width * 0.22 and re.fullmatch(r'\d{5,6}', b["text"])]
    has_plu_col = len(plu_boxes) >= 2

    hdr_qty = next((b for b in boxes if re.search(r'\bQTY\b', b["text"].upper())), None)
    hdr_konv = next((b for b in boxes if "ONVERSI" in b["text"].upper() or "KONV" in b["text"].upper()), None)
    hdr_batch = next((b for b in boxes if "KETERANGAN" in b["text"].upper() or "PRG" in b["text"].upper()), None)

    prod_boxes = [b for b in boxes if b["xc"] < img_width * 0.50 and _PRODUCT_START_RE.search(b["text"])]
    name_xmin = min((b["xmin"] for b in prod_boxes), default=img_width * (0.12 if has_plu_col else 0.02))
    name_xmax = max((b["xmax"] for b in prod_boxes), default=img_width * 0.52)

    if hdr_qty:
        # Qty values sit directly below header QTY; extend slightly to left/right for multi-digit numbers
        qty_xmin = hdr_qty["xmin"] - img_width * 0.015
        qty_xmax = (hdr_konv["xmin"] - 4) if hdr_konv else (hdr_qty["xmax"] + img_width * 0.045)
        konv_xmin = qty_xmax
        konv_xmax = (hdr_batch["xmin"] - 10) if hdr_batch and hdr_batch["xmin"] > konv_xmin else (konv_xmin + img_width * 0.12)
        if hdr_qty["yc"] > 0:
            y_top = min(y_top, hdr_qty["yc"])
    else:
        qty_xmin = max(name_xmax + 5, img_width * 0.50)
        qty_xmax = img_width * 0.75
        konv_xmin = qty_xmax
        konv_xmax = img_width * 0.86

    return {
        "has_plu_col": has_plu_col,
        "plu": (0.0, max(name_xmin - 2, img_width * 0.12)) if has_plu_col else None,
        "name": (max(0.0, name_xmin - 5), max(name_xmax + 15, qty_xmin - 5)),
        "qty": (qty_xmin, qty_xmax),
        "konv": (konv_xmin, konv_xmax),
        "batch": (max(konv_xmax, img_width * 0.78), float(img_width)),
        "x_drift": x_drift,
        "y_top": float(hdr_qty["yc"] if hdr_qty else y_top),
        "y_bot": float(y_bot),
    }


def cluster_ocr_boxes_to_rows(
    ocr_boxes: List[Dict[str, Any]],
    row_height_threshold: Optional[int] = None,
    img_width: int = 768,
    geometry: Optional[Dict[str, Any]] = None,
) -> List[List[Dict[str, Any]]]:
    """
    Groups OCR bounding boxes into horizontal table rows.
    Automatically rectifies tilted rows using table slope before Y-clustering,
    and avoids merging adjacent narrow rows by calibrating threshold from row pitch.
    """
    if not ocr_boxes:
        return []

    boxes = _enrich_boxes(ocr_boxes)
    geom = geometry or compute_table_geometry(boxes, img_width=img_width)

    if row_height_threshold is None:
        thresh = max(6.0, min(14.0, 0.45 * geom["pitch"]))
    else:
        thresh = float(row_height_threshold)

    x_ref = geom["x_ref"]
    for b in boxes:
        slope = _slope_at_y(b["yc"], geom)
        b["y_corr"] = b["yc"] - slope * (b["xc"] - x_ref)

    boxes.sort(key=lambda b: b["y_corr"])

    rows: List[List[Dict[str, Any]]] = []
    current_row: List[Dict[str, Any]] = []
    current_row_yc: Optional[float] = None

    for b in boxes:
        if current_row_yc is None:
            current_row.append(b)
            current_row_yc = b["y_corr"]
        else:
            if abs(b["y_corr"] - current_row_yc) <= thresh:
                current_row.append(b)
                # Anchor row center preferentially to left product boxes so noisy right boxes don't pull the line
                left_anchors = [x["y_corr"] for x in current_row if x["xc"] < img_width * 0.45]
                if left_anchors:
                    current_row_yc = sum(left_anchors) / len(left_anchors)
                else:
                    current_row_yc = sum(x["y_corr"] for x in current_row) / len(current_row)
            else:
                current_row.sort(key=lambda x: x["xc"])
                rows.append(current_row)
                current_row = [b]
                current_row_yc = b["y_corr"]

    if current_row:
        current_row.sort(key=lambda x: x["xc"])
        rows.append(current_row)

    # Split rows if a cluster accidentally contains >= 2 vertically distinct product anchors
    final_rows: List[List[Dict[str, Any]]] = []
    for r in rows:
        prods_in_row = [b for b in r if b["xc"] < img_width * 0.50 and _PRODUCT_START_RE.search(b["text"])]
        if len(prods_in_row) >= 2:
            prods_in_row.sort(key=lambda p: p["y_corr"])
            buckets: List[List[Dict[str, Any]]] = [[] for _ in prods_in_row]
            for b in r:
                nearest_idx = min(range(len(prods_in_row)), key=lambda idx: abs(b["y_corr"] - prods_in_row[idx]["y_corr"]))
                buckets[nearest_idx].append(b)
            for bkt in buckets:
                if bkt:
                    bkt.sort(key=lambda x: x["xc"])
                    final_rows.append(bkt)
        else:
            final_rows.append(r)

    return final_rows


def _extract_leading_plu(text: str) -> Tuple[Optional[str], str]:
    """
    Splits a glued dot-matrix cell like '300492SARIROTI TAWAR...' into
    (plu='300492', name='SARIROTI TAWAR...'). The PLU is 3-6 leading digits that
    run straight into a letter with no separator. Returns (None, text) when the
    leading digits are not a PLU prefix (e.g. the name itself starts with digits).
    """
    t = (text or "").strip()
    # OCR reads a leading '1' as I/J/l next to digits ('J4762...' for '14762...').
    m = re.match(r'^[1IJl]?(\d{3,6})(?=[A-Z])', t)
    if not m:
        return None, t
    plu = m.group(1)
    if m.group(0)[0] in "1IJl" and m.group(0)[0] != plu[0]:
        plu = m.group(0)[0].translate(str.maketrans("IJl", "111")) + plu
    return plu, t[m.end():].strip()


def _respace_glued_name(name: str) -> str:
    """
    Dot-matrix OCR frequently drops word boundaries in product names
    ('SARIROTI TAWARKUPASJUMBO', 'TAWARMSOFTJUMBO'). Insert a space at a
    lower->UPPER letter boundary so 'TAWARKUPAS' -> 'TAWAR KUPAS'. Only
    applies within an alphabetic run; digits and gram suffixes are untouched.
    """
    spaced = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', name)
    spaced = re.sub(r'(?<=[A-Z]{2})(?=[A-Z][a-z])', ' ', spaced)
    return re.sub(r'\s+', ' ', spaced).strip()


_CATALOG_VOCAB_CACHE: Optional[set] = None


def _catalog_vocabulary() -> set:
    """Every distinct word used by the master catalog ('SARI', 'KUPAS', 'JUMBO')."""
    global _CATALOG_VOCAB_CACHE
    if _CATALOG_VOCAB_CACHE is None:
        words = set()
        for item in INITIAL_CATALOG_SEED:
            for w in re.split(r"[^A-Z]+", str(item.get("name", "")).upper()):
                if len(w) > 1:
                    words.add(w)
        _CATALOG_VOCAB_CACHE = words
    return _CATALOG_VOCAB_CACHE


# Digits OCR confuses with a letter, applied only between letters. '1'/'7'->'I'
# and '0'->'O' are unambiguous; '4'/'5'/'6'/'8' are risky (they also appear in
# real grams) so they are left as digits.
_DIGIT_TO_LETTER = {"1": "I", "7": "I", "0": "O"}


def _letterize_inside_words(text: str) -> str:
    """Repair digit-for-letter misreads inside and at the end of a word.

    'ROT1KASUR' -> 'ROTIKASUR' (between letters); 'SAR1' -> 'SARI' but only
    when the repaired form is a word the catalog actually uses, so a real
    trailing number is never rewritten on a guess.
    """
    vocab = _catalog_vocabulary()

    def fix(match: "re.Match[str]") -> str:
        word = match.group(0)
        word = re.sub(
            r"(?<=[A-Z])[170](?=[A-Z])",
            lambda m: _DIGIT_TO_LETTER[m.group(0)],
            word,
        )
        m = re.fullmatch(r"([A-Z]{2,})[170]", word)
        if m and m.group(1) + "I" in vocab:
            return m.group(1) + "I"
        return word

    return re.sub(r"[A-Z][A-Z0-9]{1,}", fix, text)


def _strip_ocr_junk(name: str) -> str:
    """Cut OCR debris that trails a name and keep the gram.

    A gram marker ends the product name ('KRM4OG;PUS' -> 'KRM4OG',
    'SWCCLAE 49G;BAC' -> 'SWCCLAE 49G'). Real catalog words (the 'SW' in
    'CKT 55G SW') survive because they are looked up, not guessed at.
    """
    t = re.sub(r"[;)(\[\]|`~^_=<>\"']", " ", name)
    tokens = re.sub(r"\s+", " ", t).strip().split()
    vocab = _catalog_vocabulary()
    for i, token in enumerate(tokens):
        if re.search(r"\d\w?G$", token, re.IGNORECASE):  # 49G, KRM4OG, S00G
            keep = tokens[: i + 1]
            for extra in tokens[i + 1:]:
                if extra in vocab:
                    keep.append(extra)
                else:
                    break
            return " ".join(keep)
    return " ".join(tokens)


_GRAM_DIGIT_ALIKE = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2", "G": "6"}


def _repair_gram_token(token: str) -> str:
    """Rebuild a gram suffix OCR spelled in letters: 'BANTALSOG' -> 'BANTAL 50G',
    'KRM4OG' -> 'KRM 40G', 'KUPAGJUMBOS00G' -> 'KUPAGJUMBO 500G'.

    Tries a 3-char then a 2-char digit-alike run before the final G, and only
    accepts it when the remaining head ends in a catalog word. A single digit is
    never guessed ('KEJU2G' stays as-read, the real 29G is unrecoverable) and a
    real word ('BAG', 'EAG') fails the digit test, so nothing is invented.
    """
    if not token.endswith("G"):
        return token
    body = token[:-1]
    vocab = _catalog_vocabulary()
    # Whole body is a digit-alike run ('S00G' -> '500G'); needs 4+ chars so a
    # genuine 3-letter word can never be turned into a number.
    if 2 <= len(body) <= 3 and len(token) > 3:
        digits = "".join(
            ch if ch.isdigit() else _GRAM_DIGIT_ALIKE.get(ch, "") for ch in body
        )
        if len(digits) == len(body):
            return f"{digits}G"
    for size in (3, 2):
        if len(body) <= size:
            continue
        head, tail = body[:-size], body[-size:]
        digits = "".join(
            ch if ch.isdigit() else _GRAM_DIGIT_ALIKE.get(ch, "") for ch in tail
        )
        if len(digits) != len(tail):
            continue
        last_word = re.split(r"[^A-Z]", head)[-1]
        if last_word in vocab or head in vocab:
            return f"{head} {digits}G"
    return token


def _split_by_catalog_vocab(compact: str, min_word: int = 3) -> str:
    """Recover word boundaries in an ALL-CAPS run ('SARIROTIKASUR') by segmenting
    it against the words the catalog actually uses. Leftover characters that do
    not match any catalog word are kept together as a single token rather than
    scattered, so a real SKU word stays intact."""
    vocab = _catalog_vocabulary()
    out: List[str] = []
    i = 0
    while i < len(compact):
        best_len = 0
        for size in range(min(len(compact) - i, 12), min_word - 1, -1):
            if compact[i:i + size] in vocab:
                best_len = size
                break
        if best_len:
            out.append(compact[i:i + best_len])
            i += best_len
        else:
            # No catalog word starts here: take the shortest prefix that lets the
            # next catalog word start, so 'ROTKASUR' -> 'ROT' + 'KASUR' instead
            # of swallowing the rest of the run as one blob.
            j = i + 1
            while j < len(compact) and not any(
                compact[j:j + size] in vocab
                for size in range(min(len(compact) - j, 12), min_word - 1, -1)
            ):
                j += 1
            out.append(compact[i:j] if j < len(compact) else compact[i:])
            i = j
    return " ".join(out)


def _normalize_display_name(name: str) -> str:
    """Clean a rejected raw name for display only (never for catalog identity).

    Fixes the two OCR habits that make a handwritten/dot-matrix name unreadable:
    digit-for-letter misreads inside words, and lost word boundaries. When the
    catalog has a matching SKU the row uses the catalog spelling instead, so
    this only runs on rows that stay as-read.
    """
    if not name:
        return ""
    t = _strip_ocr_junk(name.upper())
    t = _letterize_inside_words(t)

    def fix_run(match: "re.Match[str]") -> str:
        run = match.group(0)
        if len(run) < 6 or run in _catalog_vocabulary():
            return run
        return _split_by_catalog_vocab(run)

    t = re.sub(r"[A-Z]{6,}", fix_run, t)
    # Rebuild a gram suffix OCR spelled in letters and split it off the name.
    # Run before and after the vocab split: 'KUPAGJUMBOS00G' only becomes
    # repairable once 'JUMBO' has been separated out.
    for _ in range(2):
        t = " ".join(
            _repair_gram_token(tok) if len(tok) > 3 else tok for tok in t.split()
        )
        t = re.sub(r"[A-Z]{6,}", fix_run, t)
    return re.sub(r"\s+", " ", t).strip(" ,;:-")


def _box_in_band(box: Dict[str, Any], band: Tuple[float, float], drift: float) -> bool:
    xc = box["xc"]
    return (band[0] + drift) <= xc <= (band[1] + drift)


def _normalize_konv_text(raw_tokens: List[str]) -> str:
    """
    Reconstruct clean Konversi expression ('1 * 1') from single or horizontally
    split OCR tokens (e.g. ['1*', '1'], ['1.', '1'], ['1', '1#'], ['1 * 1']).
    Returns '-' when no genuine Konversi evidence is found.
    """
    joined = " ".join(t.strip() for t in raw_tokens if t and t.strip()).strip()
    if not joined:
        return "-"
    compact = re.sub(r"\s+", "", joined)
    if re.fullmatch(r"1\s*[*xX·.#+\-]*\s*1[*xX·.#+\-]*", joined) or re.fullmatch(r"1[*xX·.#+]+", compact):
        if compact == "1":
            return "-"
        return "1 * 1"
    if re.fullmatch(r"\d+\s*[*xX·.#+\-]+\s*\d+", joined):
        return re.sub(r"\s*[*xX·.#+\-]+\s*", " * ", joined)
    return joined


def _select_name_and_plu(
    raw_name: str,
    raw_plu: str,
    clean_name_for_match: str,
    reasons: List[str],
    suggestion_out: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, str, str, float]:
    """
    Cross-validate PLU and Product Name. The raw reading is the primary value:
    the catalog only replaces it when the match is strong and unambiguous
    (`accepted`); otherwise the raw text is kept, a suggestion is recorded in
    `suggestion_out` and the row is flagged. A written PLU is never overwritten.
    Returns `(final_plu, final_name, final_unit, standard_conv, name_conf)`.
    """
    plu_digits = re.sub(r"\D", "", raw_plu or "")
    raw_clean = (clean_name_for_match or raw_name or "").strip()
    # The PLU may share the OCR box with the name ("34567 SARI ROTI ..."): keep it out of the name.
    raw_clean = re.sub(r"^\s*\d{3,6}\s+(?=\D)", "", raw_clean).strip()
    # Display-only cleanup for rows that stay as-read: fixes ROT1->ROTI style
    # digit misreads and re-splits glued words using catalog vocabulary. Rows
    # that match a SKU show the catalog spelling instead, so this never
    # competes with the catalog.
    raw_display = _normalize_display_name(raw_clean)
    matched_by_name = match_product_catalog(clean_name_for_match, plu_candidate=plu_digits or None)

    matched_by_exact_plu = None
    if len(plu_digits) >= 4:
        matched_by_exact_plu = match_product_catalog("", plu_candidate=plu_digits)
        if matched_by_exact_plu.get("match_type") != "EXACT_PLU":
            matched_by_exact_plu = None

    # Compare pure name similarity cleanly (without partial-PLU bias first)
    pure_name_match = match_product_catalog(clean_name_for_match, plu_candidate=None)

    def _suggest(m: Dict[str, Any]) -> None:
        if suggestion_out is not None and m.get("match_type") == "FUZZY_NAME":
            suggestion_out.update({
                "plu": m["plu"],
                "name": m["name"],
                "confidence": m.get("confidence"),
                "margin": m.get("margin"),
            })

    if matched_by_exact_plu is not None:
        # Full PLU read and found in the catalog: check it agrees with the written name
        if (
            pure_name_match["match_type"] == "FUZZY_NAME"
            and pure_name_match["confidence"] >= 0.78
            and pure_name_match["plu"] != matched_by_exact_plu["plu"]
        ):
            # Do NOT overwrite the written name with a catalog entry the PLU disagrees with.
            reasons.append(
                f"PLU {plu_digits} & nama '{clean_name_for_match}' tidak konsisten"
            )
            _suggest(pure_name_match)
            if pure_name_match.get("accepted"):
                return (
                    plu_digits,
                    pure_name_match["name"],
                    pure_name_match["unit"],
                    pure_name_match.get("standard_conv", "-"),
                    pure_name_match["confidence"],
                )
            return plu_digits, raw_display or "-", pure_name_match["unit"], "-", pure_name_match["confidence"]
        if len(plu_digits) != 6 and raw_clean:
            # Non-6-digit exact hits (e.g. handwriting) must be backed by the written name
            sim = calculate_similarity(normalize_dotmatrix_text(raw_clean), matched_by_exact_plu["name"].upper())
            if sim < 0.5:
                reasons.append(
                    f"PLU {plu_digits} ada di katalog ('{matched_by_exact_plu['name']}') "
                    f"tetapi nama tertulis berbeda — perlu cek"
                )
                return plu_digits, raw_display, matched_by_exact_plu["unit"], "-", round(sim, 4)
        return (
            matched_by_exact_plu["plu"],
            matched_by_exact_plu["name"],
            matched_by_exact_plu["unit"],
            matched_by_exact_plu.get("standard_conv", "-"),
            max(0.95, pure_name_match["confidence"]),
        )

    if matched_by_name.get("accepted"):
        # Identity is model name + gram. A written PLU is display-only and never
        # vetoes an accepted name match (catalog PLUs are not a field standard).
        final_plu = plu_digits if plu_digits else matched_by_name["plu"]
        final_name = matched_by_name["name"]
        final_unit = matched_by_name["unit"]
        standard_conv = matched_by_name.get("standard_conv", "-")
        return final_plu, final_name, final_unit, standard_conv, matched_by_name["confidence"]

    # Not confidently in the catalog: keep exactly what was read, offer the nearest SKU as a hint.
    _suggest(matched_by_name)
    if matched_by_name.get("match_type") == "FUZZY_NAME":
        reasons.append(
            f"Nama dibaca apa adanya; saran katalog '{matched_by_name['name']}' "
            f"({matched_by_name['confidence']:.0%}, margin {float(matched_by_name.get('margin', 0.0)):.0%}) — perlu cek"
        )
    else:
        reasons.append("Nama tidak ditemukan di katalog — dibaca apa adanya")
    return (
        plu_digits or "-",
        raw_display or "-",
        matched_by_name.get("unit", "-"),
        "-",
        matched_by_name["confidence"],
    )


def parse_row_fields(
    row_boxes: List[Dict[str, Any]],
    img_width: int = 768,
    column_bands: Optional[Dict[str, Any]] = None,
    konv_boxes_override: Optional[List[Dict[str, Any]]] = None,
    batch_boxes_override: Optional[List[Dict[str, Any]]] = None,
    exp_boxes_override: Optional[List[Dict[str, Any]]] = None,
    ket_boxes_override: Optional[List[Dict[str, Any]]] = None,
    qty_bbox_override: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Parses a clustered table row into separated fields (PLU, Nama Roti, Nama Model,
    Satuan, Qty, Konversi, No Batch, Exp Date, Keterangan) with ZERO fabrication:
    missing optional fields strictly default to '-'.
    """
    if not row_boxes:
        return {
            "plu": "-",
            "name": "-",
            "model_name": "-",
            "unit": "-",
            "qty": None,
            "conv": "-",
            "batch": "-",
            "exp_date": "-",
            "keterangan": "-",
            "conf": "0.0%",
            "status": "QUARANTINE",
            "candidates": [],
            "confs": [],
            "raw_ocr_plu": "",
            "raw_ocr_name": "",
            "raw_ocr_qty": "",
            "raw_ocr_line": "",
            "note": "Baris kosong — perlu diperiksa",
            "bbox": [0, 0, 0, 0],
            "row_bbox": [0, 0, 0, 0],
            "name_bbox": [0, 0, 0, 0],
            "qty_bbox": None,
        }

    boxes = _enrich_boxes(row_boxes)
    ymin = min(b["ymin"] for b in boxes)
    xmin = min(b["xmin"] for b in boxes)
    ymax = max(b["ymax"] for b in boxes)
    xmax = max(b["xmax"] for b in boxes)
    row_yc = sum(b["yc"] for b in boxes) / len(boxes)

    combined_text = " ".join(b["text"] for b in boxes)

    # Separate boxes by detected column bands if available
    plu_boxes, name_boxes, qty_boxes, konv_boxes, batch_boxes, exp_boxes, ket_boxes = [], [], [], [], [], [], []
    unit_token_re = re.compile(r'^(?:BAG|EAG|PCS|BOX|CTN)$', re.IGNORECASE)
    date_token_re = re.compile(r'\d{1,2}[/-](?:JAN|FEB|MAR|APR|MEI|MAY|JUN|JUL|AGU|AUG|SEP|OKT|OCT|NOV|DES|DEC|\d{2})[/-]\d{2,4}', re.IGNORECASE)

    if column_bands:
        drift = column_bands.get("x_drift", 0.0) * max(0.0, row_yc - column_bands.get("y_top", 0.0))
        plu_band = column_bands.get("plu")
        qty_band = column_bands.get("qty", (img_width * 0.55, img_width * 0.78))
        konv_band = column_bands.get("konv", (img_width * 0.78, img_width * 0.90))
        batch_band = column_bands.get("batch", (img_width * 0.85, img_width))

        for b in boxes:
            txt_clean = b["text"].strip()
            if "PRG" in txt_clean.upper() or "/202" in txt_clean:
                if date_token_re.search(txt_clean) and not txt_clean.upper().startswith("PRG"):
                    exp_boxes.append(b)
                else:
                    batch_boxes.append(b)
            elif plu_band and _box_in_band(b, plu_band, 0.0) and re.fullmatch(r'\d{5,6}', txt_clean):
                plu_boxes.append(b)
            elif unit_token_re.fullmatch(txt_clean):
                name_boxes.append(b)
            elif _box_in_band(b, qty_band, drift) and not _PRODUCT_START_RE.search(txt_clean):
                qty_boxes.append(b)
            elif _box_in_band(b, konv_band, drift):
                konv_boxes.append(b)
            elif _box_in_band(b, batch_band, drift) and len(txt_clean) > 2:
                batch_boxes.append(b)
            else:
                name_boxes.append(b)
    else:
        for b in boxes:
            txt_clean = b["text"].strip()
            if "PRG" in txt_clean.upper() or "/202" in txt_clean:
                batch_boxes.append(b)
            elif b["xc"] < img_width * 0.15 and re.fullmatch(r'\d{5,6}', txt_clean):
                plu_boxes.append(b)
            elif b["xc"] > img_width * 0.55 and len(txt_clean) <= 6 and not unit_token_re.fullmatch(txt_clean):
                if re.fullmatch(r'1\s*[*xX·.#+]\s*1?', txt_clean):
                    konv_boxes.append(b)
                else:
                    qty_boxes.append(b)
            else:
                name_boxes.append(b)

    if konv_boxes_override is not None:
        konv_boxes = _enrich_boxes(konv_boxes_override)
    if batch_boxes_override is not None:
        batch_boxes = _enrich_boxes(batch_boxes_override)
    if exp_boxes_override is not None:
        exp_boxes = _enrich_boxes(exp_boxes_override)
    if ket_boxes_override is not None:
        ket_boxes = _enrich_boxes(ket_boxes_override)

    # 1. Extract PLU, Name, Batch, Exp, Konversi, Keterangan (NEVER fabricate defaults!)
    raw_plu = " ".join(b["text"] for b in plu_boxes).strip()
    name_text_joined = " ".join(b["text"] for b in name_boxes).strip()
    if not raw_plu:
        # Dot-matrix receipts glue the PLU straight onto the name ('300492SARIROTI ...')
        glued_plu, _ = _extract_leading_plu(name_text_joined)
        if glued_plu:
            raw_plu = glued_plu
        else:
            plu_match = re.search(r'^\s*(\d{3,6})\b', name_text_joined)
            if plu_match:
                raw_plu = plu_match.group(1)

    raw_name = name_text_joined or combined_text
    # Drop a PLU still stuck to the front of the name so it never pollutes the SKU match.
    stuck_plu, unstuck = _extract_leading_plu(raw_name)
    if stuck_plu and (not raw_plu or stuck_plu.endswith(raw_plu.lstrip("0")) or raw_plu.endswith(stuck_plu)):
        raw_name = unstuck
    raw_name = _respace_glued_name(raw_name)
    raw_qty_text = " ".join(b["text"] for b in qty_boxes).strip()

    # Empty optional fields strictly return '-' (NO fake 'PRG 27/SEP/2026' or '1 * 1'!)
    if len(batch_boxes) >= 2 and not exp_boxes:
        batch_boxes_sorted = sorted(batch_boxes, key=lambda b: b["xc"])
        raw_batch = batch_boxes_sorted[0]["text"].strip() or "-"
        raw_exp_date = " ".join(b["text"] for b in batch_boxes_sorted[1:]).strip() or "-"
    else:
        raw_batch = " ".join(b["text"] for b in batch_boxes).strip() or "-"
        raw_exp_date = " ".join(b["text"] for b in exp_boxes).strip() or "-"
    raw_ket = " ".join(b["text"] for b in ket_boxes).strip() or "-"
    raw_conv = _normalize_konv_text([b["text"] for b in konv_boxes])

    # Strip trailing ;BAG / :PCS / ;BA noise from product name before catalog matching
    clean_name_for_match = re.sub(r'[:;,\s.]+\b(BAG|BA|EAG|PCS|BOX|CTN|Pcs)\b.*$', '', raw_name, flags=re.IGNORECASE).strip()
    # Dot-matrix sometimes glues the unit straight onto the gram ('DOUBLE SOFT 360GPCS').
    clean_name_for_match = re.sub(r'(\d\s*G)\s*(?:BAG|EAG|PCS|BOX|CTN)\b.*$', r'\1', clean_name_for_match, flags=re.IGNORECASE).strip()

    # 2. Match against Master Catalog & Cross-Validate PLU <-> Name cleanly
    reasons: List[str] = []
    catalog_suggestion: Dict[str, Any] = {}
    final_plu, final_name, final_unit, _, _ = _select_name_and_plu(
        raw_name=raw_name,
        raw_plu=raw_plu,
        clean_name_for_match=clean_name_for_match,
        reasons=reasons,
        suggestion_out=catalog_suggestion,
    )

    if len(_PRODUCT_START_RE.findall(raw_name)) >= 2:
        reasons.append("Kemungkinan dua baris menyatu")

    unit_match = re.search(r'[:;,\s.]+\b(PCS|BAG)\b', raw_name.upper())
    if unit_match:
        final_unit = unit_match.group(1)

    # 3. Extract Qty with ZERO silent guessing
    qty: Optional[int] = None
    candidates: List[int] = []
    confs: List[float] = []

    qty_boxes = [
        b for b in qty_boxes
        if not re.fullmatch(r'(BAG|BA|EAG|PCS|BOX|CTN)', b["text"].strip(), re.IGNORECASE)
    ]

    if qty_boxes:
        if len(qty_boxes) >= 2 and qty_boxes[-1]["text"] == "1" and not column_bands:
            target_qbox = qty_boxes[-2]
        else:
            target_qbox = qty_boxes[0]
        raw_qty_text = target_qbox["text"]
        unit_merged = re.fullmatch(r'(?:BAG|PCS|BOX|CTN)\s*[:;]?\s*(\d{1,4})', raw_qty_text.strip(), re.IGNORECASE)
        if unit_merged:
            parsed_val = int(unit_merged.group(1))
            was_ambig, qty_note = False, "numerik"
        else:
            parsed_val, was_ambig, qty_note = _normalize_digit_noise(raw_qty_text)
        if parsed_val is not None:
            if was_ambig:
                candidates = [parsed_val]
                confs = [round(target_qbox["conf"] * 0.7, 3)]
                reasons.append(f"Qty meragukan ({qty_note})")
                qty = None if re.search(r'[A-Z]', raw_qty_text.upper()) else parsed_val
            else:
                qty = parsed_val
                candidates = [parsed_val]
                confs = [target_qbox["conf"]]
                if target_qbox["conf"] < 0.85:
                    reasons.append(f"Keyakinan angka Qty rendah ({target_qbox['conf']:.0%})")
                elif parsed_val == 1 and column_bands and not konv_boxes:
                    reasons.append("Qty terbaca '1' tanpa kolom Konversi terpisah — cek agar tidak tertukar Konversi")
        else:
            reasons.append(f"Qty tidak terbaca ({qty_note})")
    else:
        search_text = raw_name if name_boxes else combined_text
        unit_qty_match = re.search(
            r'\b(?:BAG|PCS|BOX|CTN)\s*[:;]?\s*(\d{1,4})\b(?!\s*\*)',
            search_text,
            re.IGNORECASE,
        )
        if unit_qty_match:
            val = int(unit_qty_match.group(1))
            if val > 0:
                qty = val
                candidates = [val]
                confs = [0.95]
                raw_qty_text = str(val)
        else:
            reasons.append("Qty tidak terbaca di kolom")

    avg_conf = sum(b["conf"] for b in boxes) / len(boxes) if boxes else 0.0
    if not reasons and avg_conf < 0.78:
        reasons.append(f"Tingkat keyakinan OCR baris rendah ({avg_conf:.1%})")

    status = "QUARANTINE" if reasons else "CONFIRMED"
    note = "; ".join(reasons) if reasons else "Terbaca tegas."

    qty_bbox = None
    if qty_boxes:
        qb = qty_boxes[0]
        qty_bbox = [qb["ymin"], qb["xmin"], qb["ymax"], qb["xmax"]]
    elif qty_bbox_override is not None:
        qty_bbox = qty_bbox_override
    elif column_bands:
        drift = column_bands.get("x_drift", 0.0) * max(0.0, row_yc - column_bands.get("y_top", 0.0))
        qb_band = column_bands["qty"]
        q_left = qb_band[0] + drift
        q_right = qb_band[1] + drift
        if name_boxes:
            rightmost_name = max(b["xmax"] for b in name_boxes)
            if rightmost_name + 6 < q_right - 14:
                q_left = max(q_left, rightmost_name + 6)
        if konv_boxes:
            leftmost_konv = min(b["xmin"] for b in konv_boxes)
            if leftmost_konv - 6 > q_left + 14:
                q_right = min(q_right, leftmost_konv - 6)
        qty_bbox = [ymin, q_left, ymax, q_right]

    name_bbox = [
        min(b["ymin"] for b in name_boxes) if name_boxes else ymin,
        min(b["xmin"] for b in name_boxes) if name_boxes else xmin,
        max(b["ymax"] for b in name_boxes) if name_boxes else ymax,
        max(b["xmax"] for b in name_boxes) if name_boxes else int(img_width * 0.55),
    ]

    all_row_bounds = boxes + konv_boxes + batch_boxes + exp_boxes + ket_boxes
    row_bbox = [
        min(b["ymin"] for b in all_row_bounds),
        min(b["xmin"] for b in all_row_bounds),
        max(b["ymax"] for b in all_row_bounds),
        max(b["xmax"] for b in all_row_bounds),
    ]

    return {
        "plu": final_plu or "-",
        "name": final_name or "-",
        "model_name": "-",
        "unit": final_unit or "-",
        "qty": qty,
        "conv": raw_conv,
        "batch": raw_batch,
        "exp_date": raw_exp_date,
        "keterangan": raw_ket,
        "conf": f"{avg_conf:.1%}",
        "status": status,
        "candidates": candidates,
        "confs": confs,
        "raw_ocr_plu": raw_plu,
        "raw_ocr_name": raw_name,
        "catalog_suggestion": catalog_suggestion or None,
        "raw_ocr_qty": raw_qty_text,
        "raw_ocr_line": combined_text,
        "note": note,
        "bbox": [ymin, xmin, ymax, xmax],
        "row_bbox": row_bbox,
        "name_bbox": name_bbox,
        "qty_bbox": qty_bbox,
    }


def detect_declared_total(ocr_boxes: List[Dict[str, Any]]) -> Optional[int]:
    """Scans bottom receipt boxes near 'TOTAL' keyword for printed total quantity."""
    boxes = _enrich_boxes(ocr_boxes)
    if not boxes:
        return None
    max_y = max(b["yc"] for b in boxes)
    bottom_boxes = [b for b in boxes if b["yc"] >= max_y * 0.72]
    total_anchor = next((b for b in bottom_boxes if re.search(r'\bTOTAL\b', b["text"].upper())), None)
    if not total_anchor:
        return None
    same_line_nums = [
        int(b["text"]) for b in bottom_boxes
        if abs(b["yc"] - total_anchor["yc"]) <= 20 and b["xc"] > total_anchor["xc"] and re.fullmatch(r'\d{2,6}', b["text"])
    ]
    return same_line_nums[0] if same_line_nums else None


def solve_total_discrepancy(
    rows: List[Dict[str, Any]],
    declared_total: int,
    max_suggestions: int = 3,
) -> List[Dict[str, Any]]:
    """
    Priority 3 Constraint-Based Auto-Reconciliation Solver.
    Given `declared_total` and current `rows`, searches for:
    1. Single missing row whose implied Qty equals exact remaining `delta`.
    2. Single-row candidate swap (`cand - current_qty == delta`) using Top-K
       beam/Stage-2 candidates.
    3. Two-row candidate swap among uncertain/quarantined rows closing `delta`.
    Never mutates rows silently; returns ranked operator suggestions for 1-click Triage.
    """
    parsed_sum = sum(int(r["qty"]) for r in rows if r.get("qty") is not None)
    delta = int(declared_total) - parsed_sum  # amount needed to add
    missing_rows = [r for r in rows if r.get("qty") is None]
    suggestions: List[Dict[str, Any]] = []

    if delta == 0 and not missing_rows:
        return suggestions

    # Case 1: Exactly one row has missing Qty and delta > 0
    if len(missing_rows) == 1 and delta > 0:
        mr = missing_rows[0]
        rid = mr.get("id") or mr.get("row_id")
        suggestions.append({
            "swap_type": "SINGLE_MISSING_ROW",
            "confidence": 0.92,
            "rows": [{
                "row_id": rid,
                "plu": mr.get("plu", "-"),
                "name": mr.get("name", "-"),
                "current_qty": None,
                "suggested_qty": delta,
                "delta": delta,
            }],
            "reason": f"Baris #{rid} ({mr.get('name', '-')}) kosong; mengisi {delta} pcs membuat total pas {declared_total:,} pcs.",
        })

    if missing_rows:
        return suggestions[:max_suggestions]

    # Collect rows that have alternate Top-K candidates
    alt_entries = []
    for r in rows:
        cur = r.get("qty")
        if cur is None:
            continue
        cur_int = int(cur)
        cands = [int(c) for c in (r.get("candidates") or []) if c is not None and int(c) != cur_int]
        confs = list(r.get("confs") or [])
        top_conf = float(confs[0]) if confs else 0.99
        is_quar = "QUARANTINE" in str(r.get("status", ""))
        if cands:
            alt_entries.append((r, cur_int, cands, confs, top_conf, is_quar))

    # Case 2: Exact 1-row swap
    for r, cur_int, cands, confs, top_conf, is_quar in alt_entries:
        rid = r.get("id") or r.get("row_id")
        for idx, cand in enumerate(cands):
            if (cand - cur_int) == delta:
                cand_conf = float(confs[idx + 1]) if (idx + 1) < len(confs) else round(max(0.4, top_conf * 0.85), 3)
                score = round(min(0.99, cand_conf + (0.12 if is_quar else 0.0)), 3)
                suggestions.append({
                    "swap_type": "SINGLE_ROW_BEAM_SWAP",
                    "confidence": score,
                    "rows": [{
                        "row_id": rid,
                        "plu": r.get("plu", "-"),
                        "name": r.get("name", "-"),
                        "current_qty": cur_int,
                        "suggested_qty": cand,
                        "delta": delta,
                    }],
                    "reason": (
                        f"Ganti Baris #{rid} ({r.get('name', '-')}) dari {cur_int} -> {cand} "
                        f"(kandidat beam) menutup selisih {delta:+d} pcs secara eksak."
                    ),
                })

    # Case 3: Exact 2-row swap (only if no 1-row exact fix was found)
    if not suggestions:
        uncertain = [e for e in alt_entries if e[5] or e[4] < 0.92]
        n_u = len(uncertain)
        for i in range(n_u):
            r1, cur1, cands1, confs1, _, _ = uncertain[i]
            rid1 = r1.get("id") or r1.get("row_id")
            for j in range(i + 1, n_u):
                r2, cur2, cands2, confs2, _, _ = uncertain[j]
                rid2 = r2.get("id") or r2.get("row_id")
                for c1 in cands1[:3]:
                    d1 = c1 - cur1
                    for c2 in cands2[:3]:
                        d2 = c2 - cur2
                        if d1 + d2 == delta:
                            suggestions.append({
                                "swap_type": "DOUBLE_ROW_BEAM_SWAP",
                                "confidence": 0.82,
                                "rows": [
                                    {
                                        "row_id": rid1,
                                        "plu": r1.get("plu", "-"),
                                        "name": r1.get("name", "-"),
                                        "current_qty": cur1,
                                        "suggested_qty": c1,
                                        "delta": d1,
                                    },
                                    {
                                        "row_id": rid2,
                                        "plu": r2.get("plu", "-"),
                                        "name": r2.get("name", "-"),
                                        "current_qty": cur2,
                                        "suggested_qty": c2,
                                        "delta": d2,
                                    },
                                ],
                                "reason": (
                                    f"Kombinasi 2 baris: #{rid1} ({cur1}->{c1}) & #{rid2} ({cur2}->{c2}) "
                                    f"menutup selisih {delta:+d} pcs secara eksak."
                                ),
                            })
                            if len(suggestions) >= max_suggestions:
                                break
                    if len(suggestions) >= max_suggestions:
                        break
                if len(suggestions) >= max_suggestions:
                    break

    suggestions.sort(key=lambda s: s["confidence"], reverse=True)
    return suggestions[:max_suggestions]


def reconcile_receipt_total(rows: List[Dict[str, Any]], declared_total: Optional[int]) -> Dict[str, Any]:
    """Compares parsed row sum against declared paper total and proposes exact beam-based fixes."""
    parsed_sum = sum(int(r["qty"]) for r in rows if r.get("qty") is not None)
    missing_count = sum(1 for r in rows if r.get("qty") is None)
    if declared_total is None:
        return {
            "declared_total": None,
            "parsed_sum": parsed_sum,
            "discrepancy": 0,
            "matches": None,
            "suggested_fixes": [],
            "note": f"Total kertas tidak tercetak/tidak terbaca ({missing_count} baris qty kosong)." if missing_count else "Total kertas tidak tercetak pada potongan foto.",
        }
    matches = (parsed_sum == declared_total) and (missing_count == 0)
    diff = parsed_sum - declared_total
    suggested_fixes = [] if matches else solve_total_discrepancy(rows, declared_total)
    if matches:
        note = f"Cocok dengan total kertas ({declared_total:,} pcs)."
    elif suggested_fixes:
        note = f"Selisih {diff:+,} pcs terhadap total tercetak ({declared_total:,} pcs). Usulan perbaikan otomatis: {suggested_fixes[0]['reason']}"
    else:
        note = f"Selisih {diff:+,} pcs terhadap total tercetak ({declared_total:,} pcs)."
    return {
        "declared_total": declared_total,
        "parsed_sum": parsed_sum,
        "discrepancy": diff,
        "matches": matches,
        "suggested_fixes": suggested_fixes,
        "note": note,
    }


def _is_footer_line(text_upper: str) -> bool:
    if re.search(r'\b(TOTAL|SUBTOTAL|DITERIMA|DISETUJUI|MENGETAHUI)\b', text_upper):
        return True
    if "AT/FRM" in text_upper or "WARSAN" in text_upper or text_upper.startswith("..."):
        return True
    return False


def _fit_x_curve(points_yx: List[Tuple[float, float]], default_x: float) -> Tuple[float, float]:
    """Fit linear line `x = intercept + slope * y` robustly using trimmed median slope."""
    if not points_yx:
        return default_x, 0.0
    if len(points_yx) == 1:
        return float(points_yx[0][1]), 0.0
    pts = sorted(points_yx, key=lambda p: p[0])
    # Compare lower/upper thirds cleanly to reject outliers without heavy deps
    k = max(1, len(pts) // 3)
    y1 = statistics.median(p[0] for p in pts[:k])
    x1 = statistics.median(p[1] for p in pts[:k])
    y2 = statistics.median(p[0] for p in pts[-k:])
    x2 = statistics.median(p[1] for p in pts[-k:])
    if abs(y2 - y1) < 25.0:
        return statistics.median(p[1] for p in pts), 0.0
    slope = (x2 - x1) / (y2 - y1)
    if abs(slope) > 0.20:
        slope = 0.0
    intercept = x1 - slope * y1
    return intercept, slope


def _monotonic_align_qty_to_rows(
    prod_rows: List[List[Dict[str, Any]]],
    qty_boxes: List[Dict[str, Any]],
    pitch: float,
) -> Dict[int, Dict[str, Any]]:
    """
    Monotonic dynamic-programming sequence aligner between ordered left-hand
    product rows `P[0..N-1]` and right-hand Qty candidate blobs `Q[0..M-1]`.
    Handles non-linear paper folds/waves (`dy(y)` drifting +/- 20+ px smoothly
    across rows) without breaking top-to-bottom row correspondence.
    """
    n = len(prod_rows)
    m = len(qty_boxes)
    if n == 0 or m == 0:
        return {}

    p_ycs = [sum(b["yc"] for b in r) / len(r) for r in prod_rows]
    q_ycs = [q["yc"] for q in qty_boxes]

    min_dy = -max(34.0, 1.85 * pitch)
    max_dy = max(28.0, 1.50 * pitch)

    # Fast clean path when row count == qty count and every step stays smooth & within bounds
    if n == m:
        all_valid = True
        smooth_ok = True
        for i in range(n):
            dy_i = q_ycs[i] - p_ycs[i]
            if not (min_dy <= dy_i <= max_dy):
                all_valid = False
                break
            if i > 0 and abs(dy_i - (q_ycs[i - 1] - p_ycs[i - 1])) > max(10.0, 0.72 * pitch):
                smooth_ok = False
                break
        if all_valid and smooth_ok:
            return {i: qty_boxes[i] for i in range(n)}

    # General Monotonic DP for mismatched counts (skipped faint Qty rows or extra noise boxes)
    valid = [[False] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            dy = q_ycs[j] - p_ycs[i]
            if min_dy <= dy <= max_dy:
                valid[i][j] = True

    MATCH_REWARD = 80.0
    NEG_INF = -1e9
    dp = [[NEG_INF] * m for _ in range(n)]
    back = [[None] * m for _ in range(n)]

    for i in range(n):
        for j in range(m):
            if not valid[i][j]:
                continue
            dy_cur = q_ycs[j] - p_ycs[i]
            # Tiny prior only (-0.02 * |dy|) so elevated/tilted headers never drop row 1
            start_score = MATCH_REWARD - 0.02 * abs(dy_cur) - 2.0 * i - 2.0 * j
            best_score = start_score
            best_prev = None

            i_start = max(0, i - 14)
            j_start = max(0, j - 6)
            for ip in range(i_start, i):
                row_gap = i - ip
                for jp in range(j_start, j):
                    if dp[ip][jp] <= NEG_INF / 2:
                        continue
                    dy_prev = q_ycs[jp] - p_ycs[ip]
                    jump = abs(dy_cur - dy_prev)
                    max_allowed_jump = max(10.0, 0.50 * pitch + 2.5 * row_gap)
                    if jump > max_allowed_jump:
                        continue
                    skipped_p = row_gap - 1
                    skipped_q = (j - jp) - 1
                    cand_score = (
                        dp[ip][jp]
                        + MATCH_REWARD
                        - 2.0 * jump
                        - 4.0 * skipped_p
                        - 5.0 * skipped_q
                        - 0.02 * abs(dy_cur)
                    )
                    if cand_score > best_score:
                        best_score = cand_score
                        best_prev = (ip, jp)

            dp[i][j] = best_score
            back[i][j] = best_prev

    # Reconstruct highest-scoring monotonic chain
    end_best = NEG_INF
    end_pos = None
    for i in range(n):
        for j in range(m):
            if dp[i][j] > NEG_INF / 2:
                tail_pen = 0.5 * ((n - 1 - i) + (m - 1 - j))
                if dp[i][j] - tail_pen > end_best:
                    end_best = dp[i][j] - tail_pen
                    end_pos = (i, j)

    mapping: Dict[int, Dict[str, Any]] = {}
    cur = end_pos
    while cur is not None:
        ci, cj = cur
        mapping[ci] = qty_boxes[cj]
        cur = back[ci][cj]
    return mapping


def extract_structured_table_rows(
    ocr_boxes: List[Dict[str, Any]],
    img_width: int = 900,
    img_height: int = 1600,
    custom_rois: Optional[Dict[str, List[int]]] = None,
) -> List[Dict[str, Any]]:
    """
    Column-first non-linear Form 4T parser:
    1. Detects headers & table body Y range (ignoring top receipt metadata & bottom signatures).
    2. Collects ordered left-side product rows P[0..N-1].
    3. Separates right-side Konversi ('1 * 1'), Batch, Exp Date, and Keterangan cleanly using
       RANSAC/median boundary curves before isolating Qty candidates.
    4. Runs Monotonic Sequence DP alignment between P and Qty candidates so folds/waves across
       rows (e.g. y-offset bending from -21 px at top to -3 px at bottom) never drop lower rows.
    5. Interpolates exact Qty crop boxes for any Stage-1 missing row from neighboring matched rows.
    """
    boxes = _enrich_boxes(ocr_boxes)
    if not boxes:
        return []

    # 1. Find table column header anchors to demarcate top body start
    col_hdr_boxes = [
        b for b in boxes
        if any(kw in b["text"].upper() for kw in ("PLU", "NAMA BARANG", "NAMABARANG", "QTY", "KONVERSI", "<ONVERSI", "NO BATCH", "EXP DATE", "EXPDATE", "ESTRP", "EST RP"))
    ]
    header_ymax = 0.0
    if col_hdr_boxes:
        col_hdr_ys = [b["yc"] for b in col_hdr_boxes]
        med_hdr_y = statistics.median(col_hdr_ys)
        same_band_hdrs = [b for b in col_hdr_boxes if abs(b["yc"] - med_hdr_y) <= 45.0]
        if same_band_hdrs:
            header_ymax = min(b["yc"] for b in same_band_hdrs) - 6.0

    # Locate top receipt metadata block (e.g. NOMOR, JAM CETAK) above column headers
    hdr_qty = next((b for b in col_hdr_boxes if re.search(r'\bQTY\b', b["text"].upper())), None)
    hdr_konv = next((b for b in col_hdr_boxes if "ONVERSI" in b["text"].upper() or "KONV" in b["text"].upper()), None)
    hdr_batch = next((b for b in col_hdr_boxes if "BATCH" in b["text"].upper()), None)
    hdr_exp = next((b for b in col_hdr_boxes if "EXP" in b["text"].upper()), None)
    hdr_est = next((b for b in col_hdr_boxes if "EST" in b["text"].upper() or "KETERANGAN" in b["text"].upper()), None)

    # Filter body boxes cleanly and locate signature/footer Y-boundary
    footer_boxes = [
        b for b in boxes
        if re.search(r'\b(TOTAL|SUBTOTAL|DITERIMA|DISETUJUI|MENGETAHUI|DIBUAT|DIPERIKSA)\b', b["text"].upper())
        and b["yc"] > (header_ymax + 40.0 if header_ymax > 0 else img_height * 0.25)
    ]
    footer_ymin = min(b["ymin"] for b in footer_boxes) if footer_boxes else float(img_height)

    body_boxes: List[Dict[str, Any]] = []
    for b in boxes:
        up = b["text"].upper()
        if any(kw in up for kw in _HEADER_KEYWORDS) or _is_footer_line(up):
            continue
        if re.match(r'^\d{2}:\d{2}:\d{2}$', up):
            continue
        if header_ymax > 0 and b["ymax"] < header_ymax:
            continue
        if b["yc"] >= footer_ymin:
            continue
        body_boxes.append(b)

    if not body_boxes:
        return []

    # Optional custom camera ROI boxes `[ymin, xmin, ymax, xmax]` for Name and Qty columns
    roi_name = (custom_rois or {}).get("name_box") if isinstance(custom_rois, dict) else None
    roi_qty = (custom_rois or {}).get("qty_box") if isinstance(custom_rois, dict) else None
    has_custom_name = isinstance(roi_name, (list, tuple)) and len(roi_name) == 4
    has_custom_qty = isinstance(roi_qty, (list, tuple)) and len(roi_qty) == 4
    name_xmin_lim = (float(roi_name[1]) - 14.0) if has_custom_name else -1e9
    name_xmax_lim = (float(roi_name[3]) + 14.0) if has_custom_name else (img_width * 0.52)

    if has_custom_name or has_custom_qty:
        ys_top = ([float(roi_name[0])] if has_custom_name else []) + ([float(roi_qty[0])] if has_custom_qty else [])
        ys_bot = ([float(roi_name[2])] if has_custom_name else []) + ([float(roi_qty[2])] if has_custom_qty else [])
        roi_y_min = min(ys_top) - 18.0
        roi_y_max = max(ys_bot) + 18.0
        body_boxes = [b for b in body_boxes if roi_y_min <= b["yc"] <= roi_y_max]
        if not body_boxes:
            return []

    # 2. Extract left-side Product + PLU rows ordered top-to-bottom
    left_candidates = [
        b for b in body_boxes
        if name_xmin_lim <= b["xc"] <= name_xmax_lim and (
            _PRODUCT_START_RE.search(b["text"])
            or _CLIPPED_PRODUCT_RE.search(b["text"])
            or re.match(r'^\s*\d{3,6}\b', b["text"])
            or b["xmin"] < (name_xmax_lim * 0.85 if has_custom_name else img_width * 0.35)
        )
    ]
    # Exclude stray footer/signature boxes far below the last product row
    prod_anchors = sorted(
        [
            b for b in left_candidates
            if _PRODUCT_START_RE.search(b["text"])
            or _CLIPPED_PRODUCT_RE.search(b["text"])
            or len(b["text"]) >= 8
        ],
        key=lambda x: x["yc"],
    )
    if not prod_anchors:
        return []

    # Trim any stray signature far below main product table (> 3.2x pitch gap)
    diffs = [prod_anchors[i + 1]["yc"] - prod_anchors[i]["yc"] for i in range(len(prod_anchors) - 1)]
    valid_diffs = [d for d in diffs if 8.0 <= d <= 120.0]
    pitch = float(statistics.median(valid_diffs)) if valid_diffs else max(18.0, float(statistics.median(b["h"] for b in prod_anchors)) * 1.1)

    printed_anchors = [
        b for b in prod_anchors
        if _PRODUCT_START_RE.search(b["text"])
        or _CLIPPED_PRODUCT_RE.search(b["text"])
        or re.search(r'\b\d{5,6}\b', b["text"])
    ]
    last_printed_anchor = printed_anchors[-1] if printed_anchors else prod_anchors[-1]
    max_printed_yc = last_printed_anchor["yc"] + max(18.0, 0.7 * pitch)
    addendum_y_limit = min(footer_ymin, last_printed_anchor["yc"] + max(240.0, 8.0 * pitch))
    min_prod_yc = prod_anchors[0]["yc"] - max(28.0, 1.45 * pitch)

    # Exclude rotated vertical margin stickers/desk clutter (tall narrow boxes on extreme left)
    all_zone_boxes = [
        b for b in body_boxes
        if min_prod_yc <= b["yc"] <= addendum_y_limit
        and not (b["h"] > max(38.0, pitch * 2.0) and b["h"] > (b["xmax"] - b["xmin"]) * 1.4 and b["xc"] < img_width * 0.14)
    ]
    left_boxes = sorted(
        [b for b in all_zone_boxes if name_xmin_lim <= b["xc"] <= name_xmax_lim],
        key=lambda x: x["yc"],
    )

    # Merge left boxes belonging to same row (e.g. separated PLU box + Product Name box)
    left_thresh = max(5.0, 0.42 * pitch)
    clustered_left: List[List[Dict[str, Any]]] = []
    for b in left_boxes:
        if not clustered_left:
            clustered_left.append([b])
        else:
            prev_yc = sum(x["yc"] for x in clustered_left[-1]) / len(clustered_left[-1])
            if abs(b["yc"] - prev_yc) <= left_thresh:
                clustered_left[-1].append(b)
                clustered_left[-1].sort(key=lambda x: x["xc"])
            else:
                clustered_left.append([b])

    # Keep printed product lines AND handwritten addendum pairs (left text + right number below last printed row, above footer)
    right_zone_numeric = [
        b for b in all_zone_boxes
        if b["xc"] > name_xmax_lim and re.search(r'\d', b["text"])
    ]
    prod_rows: List[List[Dict[str, Any]]] = []
    addendum_row_ids: set[int] = set()
    for r in clustered_left:
        joined = " ".join(x["text"] for x in r)
        r_yc = sum(x["yc"] for x in r) / len(r)
        is_printed_match = bool(
            _PRODUCT_START_RE.search(joined)
            or _CLIPPED_PRODUCT_RE.search(joined)
            or re.search(r'\b\d{5,6}\b', joined)
        )
        if r_yc <= max_printed_yc and is_printed_match:
            prod_rows.append(r)
        elif max_printed_yc < r_yc < footer_ymin:
            alnum_len = len(re.sub(r'[^A-Za-z0-9]', '', joined))
            has_right_num = any(abs(rb["yc"] - r_yc) <= max(14.0, 0.75 * pitch) for rb in right_zone_numeric)
            if alnum_len >= 3 and (has_right_num or is_printed_match or len(joined.strip()) >= 5):
                addendum_row_ids.add(len(prod_rows))
                prod_rows.append(r)

    if not prod_rows:
        return []

    last_kept_yc = max(sum(x["yc"] for x in r) / len(r) for r in prod_rows) + max(18.0, 0.75 * pitch)
    body_boxes = [b for b in all_zone_boxes if b["yc"] <= last_kept_yc]

    max_prod_xmax = max(max(x["xmax"] for x in r) for r in prod_rows)

    # 3. Separate right-side columns via smooth linear boundary curves
    left_id_set = {id(x) for r in prod_rows for x in r}
    right_boxes = sorted([b for b in body_boxes if id(b) not in left_id_set], key=lambda x: x["yc"])

    # Detect Konversi markers ('1*', '1.', '1#', '1+', '1 * 1') to trace Konversi X-start curve
    konv_mark_re = re.compile(r'^(?:1[*xX·.#+]+|1\s*[*xX·.#+]\s*1|\d+\s*[*xX·.#+]\s*\d+)$')
    konv_markers = [b for b in right_boxes if konv_mark_re.fullmatch(b["text"].strip()) and b["xc"] > img_width * 0.62]
    # Also detect adjacent '1' + '1' pairs (horizontally separated by 15..95px)
    if len(konv_markers) < 3:
        ones = [b for b in right_boxes if b["text"].strip() in ("1", "1.", "1*") and b["xc"] > img_width * 0.65]
        for a in ones:
            for c in ones:
                if c is not a and abs(a["yc"] - c["yc"]) <= 0.45 * pitch and 15 <= (c["xmin"] - a["xmin"]) <= 95:
                    konv_markers.append(a)
                    break

    qty_roi_x1 = (float(roi_qty[1]) - 12.0) if has_custom_qty else None
    qty_roi_x2 = (float(roi_qty[3]) + 12.0) if has_custom_qty else None

    default_konv_x = (
        float(hdr_konv["xmin"])
        if hdr_konv
        else (float(qty_roi_x2) if qty_roi_x2 is not None else max(img_width * 0.78, max_prod_xmax + img_width * 0.25))
    )
    konv_intercept, konv_slope = _fit_x_curve([(b["yc"], float(b["xmin"])) for b in konv_markers], default_konv_x)

    def _x_konv_left(y: float) -> float:
        return konv_intercept + konv_slope * y

    est_default_x = float(hdr_est["xmin"]) if hdr_est else (_x_konv_left(img_height * 0.5) + img_width * 0.12)

    konv_pool: List[Dict[str, Any]] = []
    ket_pool: List[Dict[str, Any]] = []
    batch_pool: List[Dict[str, Any]] = []
    exp_pool: List[Dict[str, Any]] = []
    qty_pool: List[Dict[str, Any]] = []
    glued_qty_blobs: List[Dict[str, Any]] = []

    date_re = re.compile(r'\d{1,2}[/-](?:JAN|FEB|MAR|APR|MEI|MAY|JUN|JUL|AGU|AUG|SEP|OKT|OCT|NOV|DES|DEC|\d{2})[/-]\d{2,4}', re.IGNORECASE)
    qty_left_floor = max(max_prod_xmax + 6.0, (float(hdr_exp["xmax"]) - 8.0) if hdr_exp else (max_prod_xmax + 6.0))
    if hdr_qty:
        qty_left_floor = max(max_prod_xmax + 6.0, min(qty_left_floor, float(hdr_qty["xmin"]) - 40.0))
    if qty_roi_x1 is not None:
        qty_left_floor = max(max_prod_xmax + 4.0, qty_roi_x1)

    max_single_row_qty_h = max(26.0, pitch * 1.55)
    for b in right_boxes:
        txt = b["text"].strip()
        if re.fullmatch(r'(?:BAG|BA|EAG|PCS|BOX|CTN)', txt, re.IGNORECASE):
            # Attach unit tokens back to nearest product row rather than Keterangan/Qty
            nearest_idx = min(range(len(prod_rows)), key=lambda idx: abs(b["yc"] - (sum(x["yc"] for x in prod_rows[idx]) / len(prod_rows[idx]))))
            prod_rows[nearest_idx].append(b)
            prod_rows[nearest_idx].sort(key=lambda x: x["xc"])
            continue
        xk = _x_konv_left(b["yc"])
        x_est_start = xk + max(75.0, img_width * 0.11)
        if hdr_est:
            x_est_start = max(x_est_start, float(hdr_est["xmin"]) + konv_slope * (b["yc"] - hdr_est["yc"]) - 10.0)

        if "PRG" in txt.upper() or (hdr_batch and b["xc"] < qty_left_floor and len(txt) >= 3):
            if date_re.search(txt) and not txt.upper().startswith("PRG"):
                exp_pool.append(b)
            else:
                batch_pool.append(b)
        elif date_re.search(txt) or (hdr_exp and (float(hdr_exp["xmin"]) - 10.0) <= b["xc"] <= (float(hdr_exp["xmax"]) + 10.0)):
            exp_pool.append(b)
        elif qty_roi_x1 is not None and qty_roi_x2 is not None and qty_roi_x1 <= b["xc"] <= qty_roi_x2:
            if b["h"] > max_single_row_qty_h:
                glued_qty_blobs.append(b)
            else:
                qty_pool.append(b)
        elif b["xc"] >= xk - 8.0:
            # Right of Konversi start boundary -> either Konversi ('1*', '1', '1*1') or Keterangan/Est Rp
            if txt in ("1", "1.", "1*", "1#", "1+") or konv_mark_re.fullmatch(txt) or b["xc"] < x_est_start:
                konv_pool.append(b)
            else:
                ket_pool.append(b)
        elif b["xc"] >= qty_left_floor - 25.0 and b["xmax"] <= xk + 4.0:
            # Never pass vertically merged multi-row Qty blobs (e.g. 8 stacked numbers) as a single row
            if b["h"] > max_single_row_qty_h:
                glued_qty_blobs.append(b)
            else:
                qty_pool.append(b)
        else:
            # Stray right-hand fragment outside Qty/Konv
            if b["xmin"] > max_prod_xmax and b["h"] <= max_single_row_qty_h:
                batch_pool.append(b)

    qty_pool.sort(key=lambda b: b["yc"])

    # 4. Monotonic Sequence DP alignment between ordered product rows and Qty candidates
    row_to_qty = _monotonic_align_qty_to_rows(prod_rows, qty_pool, pitch=pitch)

    # Interpolate fallback Qty boxes for any Stage-1 missing row using neighbor matches,
    # guarding against single-row off-by-one dy outliers via the sheet-wide median dy.
    matched_indices = sorted(row_to_qty.keys())
    global_dy = (
        float(statistics.median(
            row_to_qty[k]["yc"] - (sum(b["yc"] for b in prod_rows[k]) / len(prod_rows[k]))
            for k in matched_indices
        ))
        if matched_indices
        else 0.0
    )
    max_dy_dev = max(7.0, 0.42 * pitch)
    default_qty_xc = (
        (float(roi_qty[1]) + float(roi_qty[3])) * 0.5
        if has_custom_qty
        else (float(hdr_qty["xc"]) if hdr_qty else (konv_intercept - 35.0))
    )
    default_qty_w = (
        max(28.0, (float(roi_qty[3]) - float(roi_qty[1])) * 0.5)
        if has_custom_qty
        else max(36.0, img_width * 0.065)
    )

    def _safe_dy(row_k: int) -> float:
        qk = row_to_qty[row_k]
        dy_k = qk["yc"] - (sum(b["yc"] for b in prod_rows[row_k]) / len(prod_rows[row_k]))
        return dy_k if abs(dy_k - global_dy) <= max_dy_dev else global_dy

    def _interp_qty_bbox(row_i: int, p_yc: float) -> List[float]:
        prev_i = next((k for k in reversed(matched_indices) if k < row_i), None)
        next_i = next((k for k in matched_indices if k > row_i), None)
        if prev_i is not None and next_i is not None:
            t = (row_i - prev_i) / float(next_i - prev_i)
            q_prev, q_next = row_to_qty[prev_i], row_to_qty[next_i]
            dy_est = _safe_dy(prev_i) * (1.0 - t) + _safe_dy(next_i) * t
            qx1 = q_prev["xmin"] * (1.0 - t) + q_next["xmin"] * t
            qx2 = q_prev["xmax"] * (1.0 - t) + q_next["xmax"] * t
            qh = (q_prev["h"] + q_next["h"]) * 0.5
        elif prev_i is not None:
            q_prev = row_to_qty[prev_i]
            dy_est = _safe_dy(prev_i)
            qx1, qx2, qh = q_prev["xmin"], q_prev["xmax"], q_prev["h"]
        elif next_i is not None:
            q_next = row_to_qty[next_i]
            dy_est = _safe_dy(next_i)
            qx1, qx2, qh = q_next["xmin"], q_next["xmax"], q_next["h"]
        else:
            dy_est = 0.0
            row_rightmost_left = max(x["xmax"] for x in prod_rows[row_i])
            xk_row = _x_konv_left(p_yc)
            qx2 = min(float(img_width), xk_row - 8.0) if xk_row > row_rightmost_left + 30.0 else min(float(img_width), default_qty_xc + default_qty_w)
            qx1 = max(row_rightmost_left + 8.0, qx2 - default_qty_w * 2.4)
            qh = max(24.0, pitch * 1.1)

        # Anchor to glued vertical Qty strip X-band if this row lies within a merged column blob
        for gb in glued_qty_blobs:
            if (gb["ymin"] - pitch * 0.6) <= (p_yc + dy_est) <= (gb["ymax"] + pitch * 0.6):
                qx1 = min(qx1, gb["xmin"] - 2.0) if prev_i is not None or next_i is not None else gb["xmin"] - 2.0
                qx2 = max(qx2, gb["xmax"] + 2.0) if prev_i is not None or next_i is not None else gb["xmax"] + 2.0
                break

        # Clamp height tightly to single-row pitch so neighbor rows never bleed into crop
        qh = max(14.0, min(qh, pitch * 1.25))
        # Ensure minimum horizontal span centered near right edge of Qty band
        if (qx2 - qx1) < 28.0:
            qx1 = max(0.0, qx2 - 42.0)
        q_yc = p_yc + dy_est
        return [max(0.0, q_yc - qh * 0.52), qx1, min(float(img_height), q_yc + qh * 0.52), qx2]

    # 5. Parse each aligned row into structured fields
    parsed_rows: List[Dict[str, Any]] = []
    for idx, p_boxes in enumerate(prod_rows):
        p_yc = sum(b["yc"] for b in p_boxes) / len(p_boxes)
        q_box = row_to_qty.get(idx)
        target_yc = q_box["yc"] if q_box else p_yc

        row_konv = [b for b in konv_pool if abs(b["yc"] - target_yc) <= max(9.0, 0.48 * pitch)]
        row_batch = [b for b in batch_pool if abs(b["yc"] - p_yc) <= max(9.0, 0.48 * pitch)]
        row_exp = [b for b in exp_pool if abs(b["yc"] - p_yc) <= max(9.0, 0.48 * pitch)]
        row_ket = [b for b in ket_pool if abs(b["yc"] - target_yc) <= max(9.0, 0.48 * pitch)]

        combined_row_boxes = list(p_boxes) + ([q_box] if q_box is not None else [])
        fallback_qbbox = None if q_box is not None else _interp_qty_bbox(idx, p_yc)

        parsed = parse_row_fields(
            combined_row_boxes,
            img_width=img_width,
            column_bands=None,
            konv_boxes_override=row_konv,
            batch_boxes_override=row_batch,
            exp_boxes_override=row_exp,
            ket_boxes_override=row_ket,
            qty_bbox_override=fallback_qbbox,
        )
        if idx in addendum_row_ids:
            parsed["is_addendum_zone"] = True
        parsed_rows.append(parsed)

    return parsed_rows
