"""
LangGraph shared state models.
All agents read from and write to this unified state object.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class MarketData(TypedDict, total=False):
    """Raw output from the Market Data Agent."""
    current_price: float
    open_price: float
    high_price: float
    low_price: float
    volume: int
    market_cap: float
    price_change: float
    price_change_pct: float
    fifty_two_week_high: float
    fifty_two_week_low: float
    avg_volume: int
    beta: float
    currency: str
    exchange: str
    company_name: str
    sector: str
    industry: str
    ohlcv_data: List[Dict[str, Any]]


class TechnicalData(TypedDict, total=False):
    """Raw output from the Technical Analysis Agent."""
    rsi: float
    macd: float
    macd_signal: float
    macd_histogram: float
    sma_20: float
    sma_50: float
    sma_200: float
    ema_20: float
    ema_50: float
    bb_upper: float
    bb_middle: float
    bb_lower: float
    bb_width: float
    atr: float
    obv: float
    technical_score: float
    trend: str
    signals: List[str]


class NewsData(TypedDict, total=False):
    """Raw output from the News Agent."""
    articles: List[Dict[str, Any]]
    news_summary: str
    positive_news: List[str]
    negative_news: List[str]
    neutral_news: List[str]
    catalysts: List[str]
    news_score: float
    article_count: int


class SentimentData(TypedDict, total=False):
    """Raw output from the Sentiment Agent."""
    sentiment: str         # "bullish" | "bearish" | "neutral"
    score: float           # -1.0 to 1.0
    news_sentiment: float
    analyst_sentiment: float
    social_sentiment: float
    sentiment_summary: str


class FundamentalData(TypedDict, total=False):
    """Raw output from the Fundamental Agent."""
    pe_ratio: Optional[float]
    eps: Optional[float]
    revenue_growth: Optional[float]
    debt_to_equity: Optional[float]
    roe: Optional[float]
    free_cash_flow: Optional[float]
    profit_margin: Optional[float]
    gross_margin: Optional[float]
    current_ratio: Optional[float]
    quick_ratio: Optional[float]
    forward_pe: Optional[float]
    peg_ratio: Optional[float]
    price_to_book: Optional[float]
    enterprise_value: Optional[float]
    fundamental_score: float
    valuation: str         # "undervalued" | "fairly_valued" | "overvalued"
    fundamental_summary: str


class MacroData(TypedDict, total=False):
    """Raw output from the Macro Agent."""
    fed_funds_rate: Optional[float]
    inflation_rate: Optional[float]
    gdp_growth: Optional[float]
    unemployment_rate: Optional[float]
    vix_level: Optional[float]
    sp500_trend: Optional[str]
    sector_performance: Optional[float]
    macro_score: float
    macro_summary: str
    macro_environment: str  # "favorable" | "neutral" | "unfavorable"


class PredictionData(TypedDict, total=False):
    """Raw output from the Prediction Agent."""
    direction: str          # "bullish" | "bearish" | "neutral"
    one_day_forecast: Dict[str, Any]
    one_week_forecast: Dict[str, Any]
    one_month_forecast: Dict[str, Any]
    confidence_score: float
    key_drivers: List[str]
    risks: List[str]
    reasoning: str
    composite_score: float
    weight_breakdown: Dict[str, float]


class RiskData(TypedDict, total=False):
    """Raw output from the Risk Agent."""
    risk_level: str          # "low" | "medium" | "high" | "extreme"
    risk_score: float
    volatility_risk: float
    data_quality_risk: float
    news_uncertainty_risk: float
    market_event_risk: float
    warnings: List[str]
    risk_summary: str


class StockAnalysisState(TypedDict, total=False):
    """
    Unified LangGraph state shared across all agents.
    Each agent reads the full state and returns a partial update.
    """
    # ── Input ─────────────────────────────────────────────────────────────
    ticker: str
    request_id: str
    user_id: Optional[str]

    # ── Workflow Control ──────────────────────────────────────────────────
    workflow_status: str           # "running" | "completed" | "failed"
    completed_agents: List[str]
    error: Optional[str]
    error_agent: Optional[str]

    # ── Agent Outputs ─────────────────────────────────────────────────────
    market_data: Optional[MarketData]
    technical_data: Optional[TechnicalData]
    news_data: Optional[NewsData]
    sentiment_data: Optional[SentimentData]
    fundamental_data: Optional[FundamentalData]
    macro_data: Optional[MacroData]
    prediction: Optional[PredictionData]
    risk_assessment: Optional[RiskData]

    # ── Final Output ──────────────────────────────────────────────────────
    investment_thesis: Optional[str]
    final_report: Optional[Dict[str, Any]]

    # ── Metadata ─────────────────────────────────────────────────────────
    analysis_timestamp: Optional[str]
    data_sources: List[str]
    processing_time_ms: Optional[float]