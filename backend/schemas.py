"""Pydantic request/response schemas for the FastAPI layer."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", max_length=128)


class ChatResponse(BaseModel):
    answer: str
    trace: list[dict[str, Any]] = Field(default_factory=list)
    session_id: str


class ProductOut(BaseModel):
    product_id: int
    name: str
    details: str
    price: float
    category: str
    image_url: str | None = None


class HistoryRow(BaseModel):
    message_id: int
    user_question: str
    agent_answer: str
    timestamp: str | None
