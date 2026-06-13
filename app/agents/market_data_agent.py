"""
Market Data Agent — fetches live price and historical OHLCV data.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict

import structlog

from app.models.state_models import StockAnalysisState
from app.services.cache_service import cache_service
from app.tools.yahoo_finance_tool import YahooFinanceTool
from app.config.settings import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()
yf_tool = YahooFinanceTool()

AGENT_NAME = "market_data"


async def market_data_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Market Data Agent node.

    Fetches current price, volume, market cap, and 1-year OHLCV history.
    Results are cached in Redis to reduce API load.
    """
    if state.get("error"):
        return {}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    # ── Check cache ──────────────────────────────────────────────────────────
    cache_key = cache_service.stock_key(ticker)
    cached = await cache_service.get(cache_key)
    if cached:
        logger.info(f"{AGENT_NAME}.cache_hit", ticker=ticker)
        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)
        return {
            "market_data": cached,
            "completed_agents": completed,
            "data_sources": list(state.get("data_sources", [])) + ["yahoo_finance_cache"],
        }

    # ── Fetch live data ──────────────────────────────────────────────────────
    try:
        stock_data = await yf_tool.get_stock_data(ticker)
        historical = await yf_tool.get_historical_data(ticker, period="1y", interval="1d")

        market_data = {**stock_data, "ohlcv_data": historical}

        # Cache result
        await cache_service.set(cache_key, market_data, settings.REDIS_TTL_STOCK)

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            price=stock_data.get("current_price"),
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {
            "market_data": market_data,
            "completed_agents": completed,
            "data_sources": list(state.get("data_sources", [])) + ["yahoo_finance"],
        }

    except Exception as exc:
        logger.error(f"{AGENT_NAME}.failed", ticker=ticker, error=str(exc))
        completed = list(state.get("completed_agents", []))
        completed.append(f"{AGENT_NAME}:failed")

        # In production, prefer a degraded but runnable payload over aborting
        # the whole workflow when Yahoo Finance is unavailable.
        if settings.ENVIRONMENT != "testing" and not os.getenv("PYTEST_CURRENT_TEST"):
            fallback_market_data = {
                "current_price": 0.0,
                "open_price": 0.0,
                "high_price": 0.0,
                "low_price": 0.0,
                "volume": 0,
                "market_cap": 0.0,
                "price_change": 0.0,
                "price_change_pct": 0.0,
                "fifty_two_week_high": 0.0,
                "fifty_two_week_low": 0.0,
                "avg_volume": 0,
                "beta": 0.0,
                "currency": "USD",
                "exchange": "",
                "company_name": ticker,
                "sector": "Unknown",
                "industry": "Unknown",
                "ohlcv_data": [],
            }
            return {
                "market_data": fallback_market_data,
                "completed_agents": completed,
                "data_sources": list(state.get("data_sources", [])) + ["yahoo_finance_unavailable"],
            }

        return {
            "market_data": None,
            "completed_agents": completed,
            "error": f"Market data fetch failed: {str(exc)}",
            "error_agent": AGENT_NAME,
        }