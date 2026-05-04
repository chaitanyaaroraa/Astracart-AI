"""Similarity ranking using rapidfuzz only.

Search is restricted to a single category subset (passed in by the caller).
Returns the top-K matches scored by a weighted blend of name and details.
"""
from __future__ import annotations

import logging
from typing import Sequence

from rapidfuzz import fuzz

from backend.models import Product

log = logging.getLogger(__name__)


def _score(query: str, product: Product) -> float:
    """Weighted blend: name match dominates (0.75), details adds context (0.25)."""
    name_score = fuzz.token_set_ratio(query, product.name) / 100.0
    details_score = fuzz.partial_ratio(query, product.details) / 100.0
    return 0.75 * name_score + 0.25 * details_score


def rank_products(
    query: str, products: Sequence[Product], top_k: int = 3
) -> list[tuple[Product, float]]:
    """Score every product in `products` against `query` and return the top-K.

    Callers must already have narrowed `products` to a single category — this
    function does no filtering of its own.
    """
    if not products:
        return []
    scored = [(p, _score(query, p)) for p in products]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
