"""SQLAlchemy ORM models for the `products` and `chat_history` tables."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Product(Base):
    __tablename__ = "products"

    product_id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, index=True)
    details = Column(Text, nullable=False)
    price = Column(Float, nullable=False)
    category = Column(String(64), nullable=False, index=True)
    image_url = Column(String(512), nullable=True)

    def to_dict(self) -> dict:
        return {
            "product_id": self.product_id,
            "name": self.name,
            "details": self.details,
            "price": self.price,
            "category": self.category,
            "image_url": self.image_url or "",
        }


class ChatHistory(Base):
    __tablename__ = "chat_history"

    message_id = Column(Integer, primary_key=True, autoincrement=True)
    user_question = Column(Text, nullable=False)
    agent_answer = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "message_id": self.message_id,
            "user_question": self.user_question,
            "agent_answer": self.agent_answer,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }
