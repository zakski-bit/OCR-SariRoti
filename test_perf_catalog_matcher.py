"""
Regression guards for the catalog-matcher performance rework (2026-12-07):
1. `calculate_similarity` must stay numerically identical to the classic DP-table
   Levenshtein it replaced (Myers bit-parallel + lru_cache are pure optimizations).
2. Canonical catalog match behaviors are unchanged (exact PLU, fuzzy accept, raw fallback).
"""

import random
import string

from catalog_matcher import (
    _levenshtein_distance,
    calculate_similarity,
    match_product_catalog,
    normalize_dotmatrix_text,
)


def _reference_similarity(s1: str, s2: str) -> float:
    """Classic DP-table Levenshtein, verbatim from the pre-optimization implementation."""
    s1 = s1.upper().strip()
    s2 = s2.upper().strip()
    if s1 == s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    len1, len2 = len(s1), len(s2)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return max(0.0, 1.0 - (dp[len1][len2] / max(len1, len2)))


def test_levenshtein_distance_known_values():
    assert _levenshtein_distance("KITTEN", "SITTING") == 3
    assert _levenshtein_distance("SARI ROTI TAWAR KUPAS", "SARI ROTI TAWAR KUPAS") == 0
    assert _levenshtein_distance("", "ROTI") == 4
    assert _levenshtein_distance("ROTI", "") == 4
    assert _levenshtein_distance("AB", "BA") == 2
    # Long strings exercise the big-int path (width > machine word)
    a = "SARIROTISWCOKLAT" * 12
    b = "SARIROTISWKRMKEJU" * 12
    assert _levenshtein_distance(a, b) == _levenshtein_distance(b, a) > 0


def test_calculate_similarity_identical_to_reference_dp():
    rng = random.Random(4242)
    alphabet = string.ascii_uppercase + string.digits + " .-"
    for _ in range(1200):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 48)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 48)))
        assert calculate_similarity(a, b) == _reference_similarity(a, b), (a, b)
    # Exact float equality also holds when queried twice (cache path)
    assert calculate_similarity("TAWARKUPAGJUMBO", "TAWAR KUPAS JUMBO") == calculate_similarity("TAWARKUPAGJUMBO", "TAWAR KUPAS JUMBO")


def test_normalize_dotmatrix_text_cached_stable():
    for raw in ("ROT1 TAWAR", "SARIROT7 KUPAS", "S0FT C0KLAT", ""):
        assert normalize_dotmatrix_text(raw) == normalize_dotmatrix_text(raw)


def test_match_product_catalog_canonical_behaviors_unchanged():
    # Exact 6-digit PLU from the seeded master catalog
    m = match_product_catalog("SARI ROTI TAWAR KUPAS", plu_candidate="183352")
    assert m["match_type"] == "EXACT_PLU" and m["accepted"] is True and m["confidence"] == 0.99
    # Strong fuzzy name still accepted
    m2 = match_product_catalog("SARI ROTI SW COKLAT 49G")
    assert m2["accepted"] is True and "COKLAT" in m2["name"].upper()
    # Noise stays rejected as raw
    m3 = match_product_catalog("XYZ ABC QQQ")
    assert m3["match_type"] == "UNMATCHED_RAW" and m3["accepted"] is False
