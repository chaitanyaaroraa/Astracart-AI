"""SQLAlchemy engine, CSV loader, and in-process category index.

Tools never scan the full products table: the index is grouped by category at
startup, and similarity ranking runs over one category subset at a time.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from threading import Lock

import pandas as pd
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from backend.config import settings
from backend.models import Base, ChatHistory, Product

log = logging.getLogger(__name__)

engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False},  # SQLite + FastAPI threading
    future=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

_CATEGORY_CACHE: dict[str, list[Product]] = {}
_CACHE_LOCK = Lock()


def _build_category_index() -> None:
    global _CATEGORY_CACHE
    grouped: dict[str, list[Product]] = defaultdict(list)
    with SessionLocal() as session:
        for p in session.scalars(select(Product)).all():
            session.expunge(p)
            grouped[p.category].append(p)
    with _CACHE_LOCK:
        _CATEGORY_CACHE = dict(grouped)
    log.info(
        "Category index built: %d categories, %d products total.",
        len(_CATEGORY_CACHE),
        sum(len(v) for v in _CATEGORY_CACHE.values()),
    )


def _invalidate_category_index() -> None:
    with _CACHE_LOCK:
        _CATEGORY_CACHE.clear()


def init_db(force_reload: bool = False) -> None:
    Base.metadata.create_all(bind=engine)

    csv_path = Path(settings.CSV_PATH)
    if not csv_path.exists():
        log.warning("CSV not found at %s — generating it now.", csv_path)
        from data.generate_dataset import generate_csv
        generate_csv(csv_path)

    with SessionLocal() as session:
        existing = session.scalar(select(Product).limit(1))
        if existing and not force_reload:
            log.info("Products table already populated — skipping CSV load.")
            _build_category_index()
            return

        if force_reload:
            _invalidate_category_index()
            session.query(Product).delete()
            session.commit()

        df = pd.read_csv(csv_path)
        required = {"product_id", "name", "details", "price", "category"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")
        has_image = "image_url" in df.columns

        rows = [
            Product(
                product_id=int(r.product_id),
                name=str(r.name),
                details=str(r.details),
                price=float(r.price),
                category=str(r.category).lower().strip(),
                image_url=(str(getattr(r, "image_url", "")).strip() or None)
                if has_image else None,
            )
            for r in df.itertuples(index=False)
        ]
        session.add_all(rows)
        session.commit()
        log.info("Loaded %d products into the database.", len(rows))

    _build_category_index()


def _ensure_index() -> None:
    if not _CATEGORY_CACHE:
        _build_category_index()


def list_categories() -> list[str]:
    _ensure_index()
    return sorted(_CATEGORY_CACHE.keys())


def get_products_by_category(category: str) -> list[Product]:
    """Cached subset for `category` (no DB hit). Returns a shallow copy."""
    _ensure_index()
    return list(_CATEGORY_CACHE.get(category.lower().strip(), []))


def get_all_products() -> list[Product]:
    with SessionLocal() as session:
        return list(session.scalars(select(Product)).all())


def get_products_by_price_range(
    min_price: float | None = None,
    max_price: float | None = None,
    category: str | None = None,
) -> list[Product]:
    with SessionLocal() as session:
        stmt = select(Product)
        if category:
            stmt = stmt.where(Product.category == category.lower().strip())
        if min_price is not None:
            stmt = stmt.where(Product.price >= min_price)
        if max_price is not None:
            stmt = stmt.where(Product.price <= max_price)
        stmt = stmt.order_by(Product.price.asc())
        return list(session.scalars(stmt).all())


def save_chat(user_question: str, agent_answer: str) -> int:
    with SessionLocal() as session:
        row = ChatHistory(user_question=user_question, agent_answer=agent_answer)
        session.add(row)
        session.commit()
        session.refresh(row)
        return row.message_id


def recent_chats(limit: int = 5) -> list[dict]:
    """Most recent chat rows, returned oldest-first within the slice."""
    with SessionLocal() as session:
        stmt = (
            select(ChatHistory)
            .order_by(ChatHistory.message_id.desc())
            .limit(limit)
        )
        rows = list(session.scalars(stmt).all())
        rows.reverse()
        return [r.to_dict() for r in rows]
