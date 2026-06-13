"""
FastAPI response models — strongly typed API contracts.
No 'from __future__ import annotations' — Pydantic v2 needs
real type objects at class-definition time, not deferred strings.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ForecastPoint(BaseModel):
    """Price forecast for a specific time horizon."""

    price_target: Optional[float] = None
    price_low: Optional[float] = None
    price_high: Optional[float] = None
    expected_return_pct: Optional[float] = None
    probability_up: Optional[float] = None


class TechnicalSummary(BaseModel):
    """Condensed technical indicator output."""

    rsi: Optional[float] = None
    macd: Optional[float] = None
    trend: Optional[str] = None
    technical_score: Optional[float] = None
    signals: List[str] = Field(default_factory=list)


class FundamentalSummary(BaseModel):
    """Condensed fundamental analysis output."""

    pe_ratio: Optional[float] = None
    eps: Optional[float] = None
    revenue_growth: Optional[float] = None
    fundamental_score: Optional[float] = None
    valuation: Optional[str] = None


class SentimentSummary(BaseModel):
    """Condensed sentiment output."""

    sentiment: Optional[str] = None
    score: Optional[float] = None
    summary: Optional[str] = None


class RiskSummary(BaseModel):
    """Condensed risk assessment."""

    risk_level: Optional[str] = None
    risk_score: Optional[float] = None
    warnings: List[str] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    """Full prediction API response."""

    request_id: str
    ticker: str
    company_name: Optional[str] = None
    current_price: Optional[float] = None
    analysis_timestamp: datetime

    # Core prediction
    direction: str
    confidence_score: float = Field(ge=0.0, le=1.0)

    # Forecasts
    one_day_forecast: ForecastPoint
    one_week_forecast: ForecastPoint
    one_month_forecast: ForecastPoint

    # Sub-analyses
    technical: TechnicalSummary
    fundamental: FundamentalSummary
    sentiment: SentimentSummary
    risk: RiskSummary

    # Narrative
    investment_thesis: Optional[str] = None
    key_drivers: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)
    reasoning: Optional[str] = None

    # Metadata
    data_sources: List[str] = Field(default_factory=list)
    processing_time_ms: Optional[float] = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    environment: str
    timestamp: datetime
    services: Dict[str, str] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: Optional[str] = None
    request_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HistoryResponse(BaseModel):
    """Historical predictions for a ticker."""

    ticker: str
    predictions: List[Dict[str, Any]]
    total: int