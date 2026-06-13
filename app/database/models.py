"""
SQLAlchemy ORM models for all database tables.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.database.connection import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


class Prediction(Base):
    """Stores final prediction outputs per analysis run."""

    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=generate_uuid
    )
    ticker: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    request_id: Mapped[str] = mapped_column(String(36), unique=True, nullable=False)
    user_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)

    # Core prediction
    direction: Mapped[str] = mapped_column(String(10), nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False)

    # Price context
    current_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Forecast targets
    one_day_target: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    one_week_target: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    one_month_target: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Full payload stored as JSON
    full_prediction: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    investment_thesis: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Metadata
    processing_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    agent_outputs: Mapped[list["AgentOutput"]] = relationship(
        "AgentOutput", back_populates="prediction", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_predictions_ticker_created", "ticker", "created_at"),
    )


class AgentOutput(Base):
    """Stores individual agent outputs for each prediction run."""

    __tablename__ = "agent_outputs"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=generate_uuid
    )
    prediction_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("predictions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    agent_name: Mapped[str] = mapped_column(String(64), nullable=False)
    output_data: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    execution_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationship
    prediction: Mapped["Prediction"] = relationship(
        "Prediction", back_populates="agent_outputs"
    )


class StockHistory(Base):
    """Cached OHLCV stock data to reduce yfinance API calls."""

    __tablename__ = "stock_history"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=generate_uuid
    )
    ticker: Mapped[str] = mapped_column(String(10), nullable=False)
    date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    open_price: Mapped[float] = mapped_column(Float, nullable=False)
    high_price: Mapped[float] = mapped_column(Float, nullable=False)
    low_price: Mapped[float] = mapped_column(Float, nullable=False)
    close_price: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False)
    adj_close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint("ticker", "date", name="uq_stock_ticker_date"),
        Index("ix_stock_history_ticker_date", "ticker", "date"),
    )


class NewsCache(Base):
    """Cached news articles to reduce NewsAPI calls."""

    __tablename__ = "news_cache"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=generate_uuid
    )
    ticker: Mapped[str] = mapped_column(String(10), nullable=False, index=True)
    article_url: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    published_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    sentiment_label: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    sentiment_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    raw_content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    cached_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class AuditLog(Base):
    """Immutable audit trail for all API requests."""

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=generate_uuid
    )
    request_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    endpoint: Mapped[str] = mapped_column(String(256), nullable=False)
    method: Mapped[str] = mapped_column(String(10), nullable=False)
    ticker: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False)
    response_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (Index("ix_audit_logs_created_at", "created_at"),)