"""Centralized configuration loaded from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve(path_str: str) -> str:
    p = Path(path_str)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return str(p)


class Settings:
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    DB_PATH: str = _resolve(os.getenv("DB_PATH", "data/ecommerce.db"))
    CSV_PATH: str = _resolve(os.getenv("CSV_PATH", "data/products.csv"))

    MEMORY_WINDOW: int = int(os.getenv("MEMORY_WINDOW", "5"))

    # Catalog prices are stored in USD; we render them as INR for the storefront.
    CURRENCY_SYMBOL: str = os.getenv("CURRENCY_SYMBOL", "₹")
    USD_TO_INR: float = float(os.getenv("USD_TO_INR", "83"))

    BACKEND_HOST: str = os.getenv("BACKEND_HOST", "127.0.0.1")
    BACKEND_PORT: int = int(os.getenv("BACKEND_PORT", "8010"))
    FRONTEND_HOST: str = os.getenv("FRONTEND_HOST", "127.0.0.1")
    FRONTEND_PORT: int = int(os.getenv("FRONTEND_PORT", "7870"))

    BACKEND_URL: str = os.getenv("BACKEND_URL", "http://127.0.0.1:8010")

    @property
    def DATABASE_URL(self) -> str:
        return f"sqlite:///{self.DB_PATH}"


settings = Settings()
