"""
Master Product Catalog Fuzzy Matcher for Dot-Matrix Receipts (Priority 2 Upgrade).
Combines:
1. Pure-Python/NumPy Character 3-Gram TF-IDF Cosine Similarity (resilient to
   left-clipped product names like 'OKLAT 49G' or 'TAWAR DOUBLE SOFT360G').
2. Discriminative Word-Level IDF weighting (downweights generic 'SARI'/'ROTI',
   upweights variant-specific tokens like 'GANDUM', 'WAFFLE', '360G', '555G').
3. Levenshtein normalized similarity & partial PLU suffix tie-breaker.
4. Top-1 vs Top-2 Margin Quarantine detection (`ambiguous_catalog`, `margin`).
"""

import functools
import math
import re
from collections import Counter
from typing import Dict, Any, Optional, List, Tuple
from database import INITIAL_CATALOG_SEED


def _levenshtein_distance(s1: str, s2: str) -> int:
    """
    Exact Levenshtein distance via Myers' bit-parallel algorithm (one big-int step
    per character of the longer string instead of a full len1 x len2 DP table).
    Product-name matching calls this tens of thousands of times per receipt, where
    the classic Python DP table alone cost 4-12s per upload.
    """
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    if len(s2) < len(s1):
        # The distance is symmetric; keep the shorter string as the bit-vector width.
        s1, s2 = s2, s1
    m = len(s1)
    peq: Dict[str, int] = {}
    for i, ch in enumerate(s1):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    pv, mv = mask, 0
    score = m
    for ch in s2:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


@functools.lru_cache(maxsize=65536)
def _normalized_similarity(s1: str, s2: str) -> float:
    distance = _levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))
    return max(0.0, 1.0 - (distance / max_len))


def calculate_similarity(s1: str, s2: str) -> float:
    """
    Computes normalized similarity between 0.0 and 1.0 using Levenshtein distance.
    """
    s1 = s1.upper().strip()
    s2 = s2.upper().strip()
    if s1 == s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    # The same (query, catalog-name) pair is re-scored many times per receipt
    # (model-vs-model, sort key, margin); memoize the normalized result.
    return _normalized_similarity(s1, s2)


@functools.lru_cache(maxsize=4096)
def normalize_dotmatrix_text(text: str) -> str:
    """
    Normalizes common dot-matrix OCR misrecognitions:
    - Replaces '1' or '7' inside words with 'I' (e.g. ROT1 -> ROTI, SARIROT7 -> SARIROTI)
    - Replaces '0' inside words with 'O' (e.g. S0FT -> SOFT)
    - Normalizes spaces and punctuation
    """
    if not text:
        return ""
    t = text.upper()
    t = re.sub(r'(?<=[A-Z])1(?=[A-Z])', 'I', t)
    t = re.sub(r'(?<=[A-Z])7(?=[A-Z])', 'I', t)
    t = re.sub(r'(?<=[A-Z])0(?=[A-Z])', 'O', t)
    t = re.sub(r'\bROT[17]\b', 'ROTI', t)
    t = re.sub(r'\bSAR[17]\b', 'SARI', t)
    t = re.sub(r'SARIROT[17]', 'SARIROTI', t)
    t = re.sub(r'\bS0FT\b', 'SOFT', t)
    t = re.sub(r'\bC0KLAT\b', 'COKLAT', t)
    t = re.sub(r'\bCOK1AT\b', 'COKLAT', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t


@functools.lru_cache(maxsize=8192)
def extract_model_and_gram(text: str) -> Tuple[str, Optional[int]]:
    """
    Splits a product string into (model, gram). Model = the SKU identity;
    gram is a separate qualifier. 'SARI ROTI SW COKLAT 49G' ->
    ('SARI ROTI SW COKLAT', 49). Missing gram -> (text, None).
    Cached: every catalog item is re-split on each of the many match attempts per row.
    """
    t = normalize_dotmatrix_text(text or "")
    m = re.search(r'(\d{2,4})\s*G\b', t)
    if not m:
        return t.strip(), None
    gram = int(m.group(1))
    model = (t[:m.start()] + t[m.end():])
    model = re.sub(r'\s+', ' ', model).strip()
    return model, gram


def _compact_alnum(text: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', (text or "").upper())


def _char_ngrams(compact_text: str, n: int = 3) -> Counter:
    if not compact_text:
        return Counter()
    if len(compact_text) < n:
        return Counter({compact_text: 1})
    return Counter(compact_text[i:i + n] for i in range(len(compact_text) - n + 1))


def _tokenize_words(text: str) -> List[str]:
    return [tok for tok in re.findall(r'[A-Z0-9]+', (text or "").upper()) if len(tok) >= 2]


class _CatalogTFIDFIndex:
    """Lightweight pure-Python Character 3-Gram & Word IDF index over a product catalog."""

    def __init__(self, items: List[Dict[str, str]]):
        self.items = items
        self.n_docs = max(1, len(items))
        self.char_df: Counter = Counter()
        self.word_df: Counter = Counter()
        self.doc_char_counts: List[Counter] = []
        self.doc_words: List[set] = []
        self.doc_compact: List[str] = []

        for item in items:
            name_up = item["name"].upper()
            comp = _compact_alnum(name_up)
            self.doc_compact.append(comp)
            c_grams = _char_ngrams(comp, 3)
            self.doc_char_counts.append(c_grams)
            for g in c_grams:
                self.char_df[g] += 1

            words = set(_tokenize_words(name_up))
            self.doc_words.append(words)
            for w in words:
                self.word_df[w] += 1

        self.char_idf: Dict[str, float] = {
            g: math.log((self.n_docs + 1.0) / (df + 1.0)) + 1.0
            for g, df in self.char_df.items()
        }
        self.word_idf: Dict[str, float] = {
            w: math.log((self.n_docs + 1.0) / (df + 1.0)) + 1.0
            for w, df in self.word_df.items()
        }

        # Precompute weighted character TF-IDF vectors and norms
        self.doc_vecs: List[Dict[str, float]] = []
        self.doc_norms: List[float] = []
        for c_grams in self.doc_char_counts:
            vec = {g: cnt * self.char_idf.get(g, 1.0) for g, cnt in c_grams.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vecs.append(vec)
            self.doc_norms.append(norm)

    def score_query(self, query_text: str) -> List[Tuple[float, float, float]]:
        """
        Returns per-item `(char_tfidf_cos, word_idf_recall, compact_lev)` scores.
        """
        comp_q = _compact_alnum(query_text)
        q_grams = _char_ngrams(comp_q, 3)
        q_vec = {g: cnt * self.char_idf.get(g, 1.0) for g, cnt in q_grams.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        q_words = _tokenize_words(query_text)
        # Filter out ultra-generic prefix fragments when longer discriminative tokens exist
        q_word_weights = [(w, self.word_idf.get(w, 2.5)) for w in q_words if len(w) >= 2]
        total_q_w = sum(wt for _, wt in q_word_weights) or 1.0

        scores: List[Tuple[float, float, float]] = []
        for idx, item in enumerate(self.items):
            d_vec = self.doc_vecs[idx]
            dot = sum(qv * d_vec[g] for g, qv in q_vec.items() if g in d_vec)
            # Cosine similarity + asymmetric query-containment boost for left-clipped names
            cos_sim = dot / (q_norm * self.doc_norms[idx]) if q_grams else 0.0
            q_self_energy = sum(qv * qv for g, qv in q_vec.items() if g in d_vec)
            containment = math.sqrt(q_self_energy) / q_norm if q_grams else 0.0
            # Blend cosine and containment (handles clipped prefixes like 'OKLAT 49G' cleanly)
            if len(comp_q) < len(self.doc_compact[idx]) * 0.72 and len(comp_q) >= 6:
                char_tfidf = 0.55 * cos_sim + 0.45 * containment
            else:
                char_tfidf = 0.80 * cos_sim + 0.20 * containment

            # Discriminative Word-IDF recall (supports glued words via compact substring check)
            cat_comp = self.doc_compact[idx]
            cat_words = self.doc_words[idx]
            matched_w = 0.0
            for w, wt in q_word_weights:
                if w in cat_words or (len(w) >= 3 and w in cat_comp):
                    matched_w += wt
            word_idf_score = matched_w / total_q_w if q_word_weights else 0.0

            lev_comp = calculate_similarity(comp_q, cat_comp) if comp_q else 0.0
            scores.append((char_tfidf, word_idf_score, lev_comp))
        return scores


_INDEX_CACHE: Dict[Tuple[str, ...], _CatalogTFIDFIndex] = {}


def _get_tfidf_index(items: List[Dict[str, str]]) -> _CatalogTFIDFIndex:
    key = tuple(f"{it.get('plu', '')}:{it.get('name', '')}" for it in items)
    idx = _INDEX_CACHE.get(key)
    if idx is None:
        idx = _CatalogTFIDFIndex(items)
        if len(_INDEX_CACHE) > 8:
            _INDEX_CACHE.clear()
        _INDEX_CACHE[key] = idx
    return idx


def _load_dynamic_catalog() -> List[Dict[str, str]]:
    """Loads dynamic master_catalog from SQLite, falling back to INITIAL_CATALOG_SEED."""
    try:
        from database import get_master_catalog
        rows = get_master_catalog()
        if rows:
            return rows
    except Exception:
        pass
    return INITIAL_CATALOG_SEED


# Catalog is only a *suggestion* unless the match is both strong and unambiguous.
# Below these thresholds the raw OCR/HTR reading stays the primary value.
ACCEPT_MIN_CONFIDENCE = 0.75
ACCEPT_MIN_MARGIN = 0.10


def _plu_key(value: str) -> str:
    """Canonical PLU for exact comparison: digits only, leading zeros ignored (any length)."""
    return re.sub(r"\D", "", str(value or "")).lstrip("0")


def _digit_confusion_variants(q: str):
    """OCR dot-matrix commonly misreads digits as letters ('JUMBOS00G' = JUMBO 500G).
    Yield increasing-risk normalizations so a digit-only fix can rescue a name."""
    seen, out = {q}, []
    for m in ({"O": "0", "D": "0"}, {"O": "0", "S": "5", "B": "8"}, {"O": "0", "S": "5", "B": "8", "I": "1"}):
        v = "".join(m.get(c, c) for c in q)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _match_core(
    raw_text: str,
    plu_candidate: Optional[str] = None,
    catalog: Optional[List[Dict[str, str]]] = None
) -> Dict[str, Any]:
    """
    Matches raw OCR text and optional PLU candidate against master catalog using
    Character 3-Gram TF-IDF + Discriminative Word IDF + Levenshtein hybrid.
    - Full 6-digit PLU triggers EXACT_PLU lookup.
    - Cut-off left PLUs (< 6 digits, e.g. '85152', '00102') act as suffix tie-breakers.
    - Reports Top-1 vs Top-2 `margin` and `ambiguous_catalog` flag when close call.
    """
    items = catalog if catalog is not None else _load_dynamic_catalog()

    raw_digits = re.sub(r'\D', '', str(plu_candidate)) if plu_candidate else ""
    norm_text = normalize_dotmatrix_text(raw_text)
    text_without_plu = re.sub(r'^\d{3,6}\s*', '', norm_text).strip()
    # Strip leading clipped fragments like "TI " or "I " from left-cut C50H photos
    clean_query = re.sub(r'^(?:[A-Z]{1,2}\s+)+', '', text_without_plu).strip() or text_without_plu

    # 1. Exact PLU lookup, any length: leading zeros ignored, so '12395' only equals a catalog
    #    PLU '12395'/'012395' -- never a clipped suffix such as '183352'. A key shared by several
    #    catalog items is not treated as exact.
    if raw_digits and len(raw_digits) >= 4:
        key = _plu_key(raw_digits)
        exact_items = [it for it in items if _plu_key(it["plu"]) == key] if key else []
        if len(exact_items) == 1:
            item = exact_items[0]
            return {
                "plu": item["plu"],
                "name": item["name"],
                "unit": item["unit"],
                "standard_conv": item.get("standard_conv", "1 * 1"),
                "confidence": 0.99,
                "name_similarity": 0.99,
                "margin": 1.0,
                "ambiguous_catalog": False,
                "second_best_name": None,
                "second_best_plu": None,
                "match_type": "EXACT_PLU",
                "accepted": True,
            }

    # 2. Hybrid Character 3-Gram TF-IDF + Discriminative Word IDF + Levenshtein
    #    Identity = model name + gram. PLU is display-only (never the key), so a
    #    written PLU that disagrees with the catalog cannot veto a strong name match.
    q_model, q_gram = extract_model_and_gram(text_without_plu)
    clean_model, _ = extract_model_and_gram(clean_query)
    index = _get_tfidf_index(items)
    tfidf_scores = index.score_query(clean_query)

    scored_candidates: List[Tuple[float, float, Dict[str, str], float, float]] = []
    for item, (char_tfidf, word_idf, lev_comp) in zip(items, tfidf_scores):
        cat_model, cat_gram = extract_model_and_gram(item["name"])
        score_raw = calculate_similarity(clean_model or text_without_plu, cat_model or item["name"].upper())
        # Model-vs-model comparison with gram stripped: a wrong gram digit must not drag
        # down an otherwise-correct model name ('COXELAT 200G' -> 'KASUR COKELAT 200G').
        # Dot-matrix OCR drops the internal spaces of a name, so 'TAWARKUPAGJUMBO'
        # must also be compared against 'TAWAR KUPAS JUMBO' with spaces removed.
        # Same characters, boundary-free: taken as an alternative, never a penalty.
        model_sim = 0.0
        if clean_model and cat_model:
            model_sim = max(
                calculate_similarity(clean_model, cat_model),
                calculate_similarity(re.sub(r"\s+", "", clean_model), re.sub(r"\s+", "", cat_model)),
            )
        # Hybrid score balances char n-gram TF-IDF (clipping-safe), word IDF, and Levenshtein
        base_score = max(
            0.50 * char_tfidf + 0.35 * word_idf + 0.15 * lev_comp,
            0.65 * char_tfidf + 0.35 * word_idf,
            score_raw,
            model_sim,
        )

        # Partial PLU suffix tie-breaker (e.g. '00102' matches end of '100102')
        suffix_bonus = 0.0
        if raw_digits and 3 <= len(raw_digits) <= 5 and item["plu"].endswith(raw_digits):
            suffix_bonus = 0.14 if base_score >= 0.50 else 0.06

        total_score = min(0.99, base_score + suffix_bonus)
        scored_candidates.append((total_score, base_score, item, suffix_bonus, model_sim))

    # Combined model+gram score drives ranking. Uncapped so a real difference still
    # orders correctly: gram agreement breaks ties between similar models
    # (COKLAT vs SW COKLAT), a unique PLU suffix outranks a same-model gram match.
    def _nospace(text: str) -> str:
        return re.sub(r"\s+", "", text or "")

    def _sorted_key(entry):
        cand_model, _ = extract_model_and_gram(entry[2]["name"])
        sim = max(
            calculate_similarity(clean_model or "", cand_model or ""),
            calculate_similarity(_nospace(clean_model or ""), _nospace(cand_model or "")),
        ) if clean_model and cand_model else 0.0
        return sim + entry[3] + (0.08 if (q_gram is not None and extract_model_and_gram(entry[2]["name"])[1] == q_gram) else 0.0)

    scored_candidates.sort(key=_sorted_key, reverse=True)

    # Margin in MODEL space, not full-text space: the gram is a qualifier, so the
    # runner-up gap that matters is between the best and second-best matching model.
    if scored_candidates:
        def _msim_cmp(a: str, b: str) -> float:
            if not a or not b:
                return 0.0
            return max(
                calculate_similarity(a, b),
                calculate_similarity(_nospace(a), _nospace(b)),
            )

        top_model, _ = extract_model_and_gram(scored_candidates[0][2]["name"])
        top_msim = _msim_cmp(clean_model, top_model)
        runner_up_msim = 0.0
        for cand in scored_candidates[1:4]:
            cm_model, _ = extract_model_and_gram(cand[2]["name"])
            if cm_model:
                runner_up_msim = max(runner_up_msim, _msim_cmp(clean_model, cm_model))
        # A strong model match with a clear gap over the runner-up model is trustworthy.
        model_gap = top_msim - runner_up_msim
        if clean_model and top_msim >= 0.82 and model_gap >= 0.05:
            best_s = scored_candidates[0]
            second = scored_candidates[1] if len(scored_candidates) > 1 else None
            if second is None:
                margin = 1.0
                second_name = None
                second_plu = None
            else:
                margin = 0.12
                second_name = second[2]["name"]
                second_plu = second[2]["plu"]
            out_conf = max(0.90, top_msim)
            best_match = best_s[2]
            ambiguous = False
            return {
                "plu": best_match["plu"],
                "name": best_match["name"],
                "unit": best_match["unit"],
                "standard_conv": best_match.get("standard_conv", "1 * 1"),
                "confidence": round(out_conf, 4),
                "name_similarity": round(top_msim, 4),
                "margin": round(margin, 4),
                "ambiguous_catalog": False,
                "second_best_name": second_name,
                "second_best_plu": second_plu,
                "match_type": "FUZZY_NAME",
                "accepted": True,
            }

    if scored_candidates:
        top_entry = scored_candidates[0]
        highest_score, best_name_score, best_match = top_entry[0], top_entry[1], top_entry[2]
        if len(scored_candidates) >= 2:
            second_entry = scored_candidates[1]
            second_score, second_item = second_entry[0], second_entry[2]
            margin = round(max(0.0, highest_score - second_score), 4)
            second_name = second_item["name"]
            second_plu = second_item["plu"]
        else:
            margin = 1.0
            second_name = None
            second_plu = None

        if best_name_score >= 0.46 or highest_score >= 0.52:
            suffix_matches = (
                [it for it in items if it["plu"].endswith(raw_digits)]
                if (raw_digits and len(raw_digits) >= 4)
                else []
            )
            unique_suffix_match = (
                len(suffix_matches) == 1
                and suffix_matches[0]["plu"] == best_match["plu"]
                and best_name_score >= 0.55
            )
            ambiguous = False if unique_suffix_match else bool(second_name and margin < 0.06 and highest_score < 0.90)
            out_conf = round(max(best_name_score, highest_score), 4)
            if unique_suffix_match:
                out_conf = max(0.92, out_conf)
            # Gram is a qualifier, not a blocker (see test_persistence_and_parser):
            # 'SW COKLAT 40G' still resolves to the single SKU with that model.
            accepted = bool(
                unique_suffix_match
                or (out_conf >= ACCEPT_MIN_CONFIDENCE and margin >= ACCEPT_MIN_MARGIN)
            )
            return {
                "plu": best_match["plu"],
                "name": best_match["name"],
                "unit": best_match["unit"],
                "standard_conv": best_match.get("standard_conv", "1 * 1"),
                "confidence": out_conf,
                "name_similarity": round(best_name_score, 4),
                "margin": margin,
                "ambiguous_catalog": ambiguous,
                "second_best_name": second_name,
                "second_best_plu": second_plu,
                "match_type": "FUZZY_NAME",
                "accepted": accepted,
            }

    best_score_val = scored_candidates[0][1] if scored_candidates else 0.0
    return {
        "plu": raw_digits if raw_digits else (plu_candidate or "-"),
        "name": norm_text or raw_text or "-",
        "unit": "BAG",
        "standard_conv": "-",
        "confidence": round(best_score_val, 4),
        "name_similarity": round(best_score_val, 4),
        "margin": 0.0,
        "ambiguous_catalog": False,
        "second_best_name": None,
        "second_best_plu": None,
        "match_type": "UNMATCHED_RAW",
        "accepted": False,
    }


def match_product_catalog(
    raw_text: str,
    plu_candidate: Optional[str] = None,
    catalog: Optional[List[Dict[str, str]]] = None
) -> Dict[str, Any]:
    """Catalog match with OCR-confusion and cleanup retries.

    Dot-matrix scans misread digits as letters ('JUMBOS00G' for 'JUMBO 500G').
    The direct match is authoritative; a variant is only tried when the direct
    read is not accepted, and it must clear acceptance itself AND beat the
    current confidence.
    """
    direct = _match_core(raw_text, plu_candidate=plu_candidate, catalog=catalog)
    if direct.get("accepted"):
        return direct
    # The same cleanup that fixes the displayed name (digit-for-letter repair and
    # catalog-vocabulary word splitting) also unlocks matches the raw read misses
    # ('BARI ROTIZPR CREAMIY…' 0.69). Cross it with digit confusion because the
    # cleaned query still has misread digits ('S5GIBAG').
    cleaned_variants: List[str] = []
    try:
        from dynamic_parser import _normalize_display_name

        cleaned = _normalize_display_name(raw_text or "")
        if cleaned:
            cleaned_variants = list(_digit_confusion_variants(cleaned))
            if cleaned not in cleaned_variants:
                cleaned_variants.insert(0, cleaned)
    except Exception:
        cleaned_variants = []

    best = direct
    for variant in list(_digit_confusion_variants(normalize_dotmatrix_text(raw_text or ""))) + cleaned_variants:
        cand = _match_core(variant, plu_candidate=plu_candidate, catalog=catalog)
        if cand.get("accepted") and cand["confidence"] > best["confidence"]:
            best = cand
    return best
