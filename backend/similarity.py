"""Similarity ranking: SBERT cosine (primary) → RapidFuzz (fallback)."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Sequence

import numpy as np

from backend.models import Product

log = logging.getLogger(__name__)

_SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_sbert():
    try:
        from sentence_transformers import SentenceTransformer
        log.info("Loading SBERT model %s ...", _SBERT_MODEL_NAME)
        return SentenceTransformer(_SBERT_MODEL_NAME)
    except Exception as exc:
        log.warning("SBERT unavailable (%s) — falling back to RapidFuzz.", exc)
        return None


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a) + 1e-12)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return b_norm @ a_norm


def _rank_with_sbert(
    query: str, products: Sequence[Product], top_k: int
) -> list[tuple[Product, float]] | None:
    model = _load_sbert()
    if model is None:
        return None
    # Embed `name + details` so feature-style queries still match semantically.
    texts = [f"{p.name}. {p.details}" for p in products]
    try:
        product_vecs = np.asarray(model.encode(texts, show_progress_bar=False))
        query_vec = np.asarray(model.encode([query], show_progress_bar=False))[0]
    except Exception as exc:  # pragma: no cover
        log.warning("SBERT encode failed (%s) — falling back to fuzzy.", exc)
        return None
    scores = _cosine(query_vec, product_vecs)
    order = np.argsort(-scores)[:top_k]
    return [(products[i], float(scores[i])) for i in order]


def _rank_with_fuzzy(
    query: str, products: Sequence[Product], top_k: int
) -> list[tuple[Product, float]]:
    try:
        from rapidfuzz import fuzz
    except ImportError:  # pragma: no cover — last-resort
        log.warning("RapidFuzz missing — using naive substring score.")
        q = query.lower()
        scored = [
            (p, 1.0 if q in p.name.lower() else (0.5 if q in p.details.lower() else 0.0))
            for p in products
        ]
    else:
        scored = [
            (p, 0.75 * fuzz.token_set_ratio(query, p.name) / 100.0
                + 0.25 * fuzz.partial_ratio(query, p.details) / 100.0)
            for p in products
        ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def rank_products(
    query: str, products: Sequence[Product], top_k: int = 3
) -> list[tuple[Product, float]]:
    if not products:
        return []
    sbert = _rank_with_sbert(query, products, top_k)
    return sbert if sbert is not None else _rank_with_fuzzy(query, products, top_k)
