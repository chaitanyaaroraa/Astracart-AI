"""FastAPI entry point. Run: `uvicorn backend.main:app --reload --port 8010`."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from backend import database as db
from backend.agent import MODEL_FALLBACK, answer_cache, run_agent
from backend.config import settings
from backend.schemas import ChatRequest, ChatResponse, HistoryRow, ProductOut

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("ecom-agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Initializing database from %s", settings.CSV_PATH)
    db.init_db()
    yield


app = FastAPI(
    title="AstraCart AI — Intelligent E-commerce Agent",
    version="1.1.0",
    description=(
        "LLM agent over a 100-product catalog with category-restricted "
        "similarity search and parallel comparison."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict:
    return {
        "service": "astracart-ai",
        "name": "AstraCart AI: Intelligent E-commerce Agent",
        "model": settings.GEMINI_MODEL,
        "model_fallback_chain": MODEL_FALLBACK,
        "answer_cache_entries": len(answer_cache._data),
        "memory_window": settings.MEMORY_WINDOW,
        "categories": db.list_categories(),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        result = run_agent(req.message, session_id=req.session_id)
    except Exception as exc:
        # Last-resort safety net: run_agent already converts known errors,
        # but anything unexpected returns a 200 with a friendly message.
        log.exception("Agent failure")
        result = {
            "answer": f"⚠️ Unexpected error. Please retry.\n\n_{exc}_",
            "trace": [],
        }

    db.save_chat(user_question=req.message, agent_answer=result["answer"])
    return ChatResponse(
        answer=result["answer"],
        trace=result.get("trace", []),
        session_id=req.session_id,
    )


@app.get("/products", response_model=list[ProductOut])
def list_products(
    category: str | None = Query(default=None),
    min_price: float | None = Query(default=None, ge=0),
    max_price: float | None = Query(default=None, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[ProductOut]:
    rows = db.get_products_by_price_range(
        min_price=min_price, max_price=max_price, category=category
    )
    return [ProductOut(**p.to_dict()) for p in rows[:limit]]


@app.get("/categories")
def categories() -> list[str]:
    return db.list_categories()


@app.get("/history", response_model=list[HistoryRow])
def history(limit: int = Query(default=20, ge=1, le=200)) -> list[HistoryRow]:
    return [HistoryRow(**r) for r in db.recent_chats(limit=limit)]


@app.post("/admin/cache/clear")
def clear_answer_cache() -> dict:
    n = len(answer_cache._data)
    answer_cache.clear()
    return {"status": "ok", "cleared_entries": n}


@app.post("/admin/reload")
def reload_db() -> dict:
    db.init_db(force_reload=True)
    return {"status": "ok", "products_loaded": len(db.get_all_products())}
