"""LangChain tools (@tool) backed by category-restricted similarity search.

Both tools return JSON-serializable dicts containing structured fields plus a
`markdown` field of HTML-in-Markdown product cards / comparison tables that
the frontend renders directly. The agent in `backend/agent.py` reads the
`markdown` field verbatim — there is no second LLM call to summarise.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from html import escape as _esc
from typing import Any

from langchain_core.tools import tool

from backend import database as db
from backend.config import settings
from backend.models import Product
from backend.similarity import rank_products

log = logging.getLogger(__name__)

PLACEHOLDER_IMAGE = "https://placehold.co/600x400/png?text=AstraCart"


def _img_src(product: dict) -> str:
    return (product.get("image_url") or "").strip() or PLACEHOLDER_IMAGE


def _format_price(usd: float) -> str:
    """USD → INR with Indian-style 1,23,456 grouping."""
    inr = int(round(float(usd) * settings.USD_TO_INR))
    s = str(inr)
    if len(s) <= 3:
        grouped = s
    else:
        last3, rest = s[-3:], s[:-3]
        rev = rest[::-1]
        chunks = [rev[i:i + 2] for i in range(0, len(rev), 2)]
        grouped = ",".join(c[::-1] for c in chunks[::-1]) + "," + last3
    return f"{settings.CURRENCY_SYMBOL}{grouped}"


def _resolve_category(category: str | None) -> str | None:
    """Fuzzy-match free text to a known catalog category."""
    if not category:
        return None
    cats = db.list_categories()
    needle = category.lower().strip().replace(" ", "_")
    if needle in cats:
        return needle
    for c in cats:
        if needle in c or c in needle:
            return c
    try:
        from rapidfuzz import process
        match = process.extractOne(needle, cats)
        if match and match[1] >= 70:
            return match[0]
    except ImportError:  # pragma: no cover
        pass
    return None


def _match_within_category(
    query: str, category: str, top_k: int
) -> tuple[str | None, list[tuple[Product, float]], str | None]:
    """Resolve category → load subset → rapidfuzz-rank within it."""
    resolved = _resolve_category(category)
    if resolved is None:
        return None, [], (
            f"Unknown category {category!r}. "
            f"Available: {db.list_categories()}"
        )
    subset = db.get_products_by_category(resolved)
    if not subset:
        return resolved, [], f"No products found in category {resolved!r}."
    return resolved, rank_products(query, subset, top_k=top_k), None


# ---------- markdown formatters (HTML inside, styled by frontend.py CSS) ----------

def _md_product_card(p: dict, score: float | None = None) -> str:
    name = _esc(p["name"])
    score_chip = (
        f'<span class="ac-product-score">match {score:.0%}</span>'
        if score is not None else ""
    )
    return (
        '<div class="ac-product-card">'
        f'<img class="ac-product-img" src="{_esc(_img_src(p))}" alt="{name}" '
        f'loading="lazy" onerror="this.onerror=null;this.src=\'{_esc(PLACEHOLDER_IMAGE)}\';" />'
        '<div class="ac-product-body">'
        f'<div class="ac-product-name">{name}</div>'
        f'<div class="ac-product-price">{_esc(_format_price(p["price"]))}</div>'
        f'<div class="ac-product-desc">{_esc(p["details"])}</div>'
        f'{score_chip}'
        '</div></div>'
    )


def _md_details_block(query: str, category: str, matches: list[dict]) -> str:
    if not matches:
        return f"_No products matched **{query}** in **{category}**._"
    header = f"**Top {len(matches)} matches for `{_esc(query)}` in `{_esc(category)}`**\n\n"
    cards = "".join(_md_product_card(m, score=m.get("score")) for m in matches)
    return header + f'<div class="ac-product-grid">{cards}</div>'


def _md_comparison_image_row(p1: dict, p2: dict) -> str:
    placeholder = _esc(PLACEHOLDER_IMAGE)

    def _cell(p: dict) -> str:
        name = _esc(p["name"])
        return (
            '<div class="ac-compare-cell">'
            f'<img class="ac-compare-img" src="{_esc(_img_src(p))}" alt="{name}" '
            f'loading="lazy" onerror="this.onerror=null;this.src=\'{placeholder}\';" />'
            f'<div class="ac-compare-name">{name}</div>'
            f'<div class="ac-compare-price">{_esc(_format_price(p["price"]))}</div>'
            '</div>'
        )

    return f'<div class="ac-compare-row">{_cell(p1)}{_cell(p2)}</div>'


def _md_comparison_table(p1: dict, p2: dict) -> str:
    rows = [
        ("Price", _format_price(p1["price"]), _format_price(p2["price"])),
        ("Category",
         p1["category"].replace("_", " ").title(),
         p2["category"].replace("_", " ").title()),
        ("Key Features", p1["details"], p2["details"]),
    ]
    table = [
        f"| Attribute | {p1['name']} | {p2['name']} |",
        "|:---|:---|:---|",
    ]
    for label, a, b in rows:
        # Escape pipes so the table stays well-formed.
        table.append(f"| **{label}** | {a.replace('|', '\\|')} | {b.replace('|', '\\|')} |")

    cheaper, pricier = (p1, p2) if p1["price"] < p2["price"] else (p2, p1)
    recommendation = (
        f"\n**Recommendation:** Pick **{cheaper['name']}** if budget matters "
        f"({_format_price(cheaper['price'])} vs {_format_price(pricier['price'])}); "
        f"choose **{pricier['name']}** for the premium feature set."
    )
    return (
        "## Comparison\n\n"
        + _md_comparison_image_row(p1, p2)
        + "\n\n" + "\n".join(table) + "\n" + recommendation
    )


def _resolve_one_side(name: str, category: str) -> dict[str, Any]:
    resolved, ranked, err = _match_within_category(name, category, top_k=1)
    if err:
        return {"ok": False, "error": err, "match": None}
    if not ranked:
        return {
            "ok": False,
            "error": f"No match found for {name!r} in {resolved!r}.",
            "match": None,
        }
    best, score = ranked[0]
    return {
        "ok": True,
        "error": None,
        "match": {
            "query_name": name,
            "query_category": resolved,
            "match_score": round(score, 4),
            **best.to_dict(),
        },
    }


# ---------- LangChain tools ----------

@tool
def get_product_details(name: str, category: str) -> dict[str, Any]:
    """Look up the top 3 most similar products to `name` within `category`.

    Use this when the user asks about a specific product, wants details on a
    product, or describes a feature ('a phone with great camera'). The
    `category` argument MUST be one of: smartphones, laptops, headphones,
    smartwatches, tablets, cameras, tvs, gaming_consoles, speakers,
    accessories. Returns a dict with keys `ok`, `category`, `query`,
    `matches` (list of products with similarity scores), and `markdown`
    (rendered product cards).
    """
    resolved, ranked, err = _match_within_category(name, category, top_k=3)
    if err:
        return {"ok": False, "error": err, "matches": [], "markdown": err}
    matches = [{**p.to_dict(), "score": round(score, 4)} for p, score in ranked]
    return {
        "ok": True,
        "category": resolved,
        "query": name,
        "matches": matches,
        "markdown": _md_details_block(name, resolved or "", matches),
        "error": None,
    }


@tool
def compare_products(
    product_name_1: str,
    product_name_2: str,
    category_1: str,
    category_2: str,
) -> dict[str, Any]:
    """Compare two products side-by-side.

    Use whenever the user asks to compare, contrast, or pick between two
    named items. Each `category_*` argument MUST be one of: smartphones,
    laptops, headphones, smartwatches, tablets, cameras, tvs,
    gaming_consoles, speakers, accessories. Returns a dict with keys `ok`,
    `products` (the two best-matching products), and `markdown` (a rendered
    comparison table). Each side is resolved in parallel.
    """
    with ThreadPoolExecutor(max_workers=2) as ex:
        r1 = ex.submit(_resolve_one_side, product_name_1, category_1).result()
        r2 = ex.submit(_resolve_one_side, product_name_2, category_2).result()

    if not r1["ok"]:
        return {"ok": False, "error": r1["error"], "products": [], "markdown": r1["error"]}
    if not r2["ok"]:
        return {"ok": False, "error": r2["error"], "products": [], "markdown": r2["error"]}

    p1, p2 = r1["match"], r2["match"]
    return {
        "ok": True,
        "error": None,
        "products": [
            {"label": "product_1", **p1},
            {"label": "product_2", **p2},
        ],
        "markdown": _md_comparison_table(p1, p2),
    }
