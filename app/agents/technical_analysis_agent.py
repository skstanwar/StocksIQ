"""
Technical Analysis Agent — computes RSI, MACD, Bollinger Bands, and more.
"""

from __future__ import annotations

import time
from typing import Any, Dict

import structlog

from app.models.state_models import StockAnalysisState
from app.services.cache_service import cache_service
from app.tools.technical_indicators_tool import TechnicalIndicatorsTool
from app.config.settings import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()
tech_tool = TechnicalIndicatorsTool()

AGENT_NAME = "technical_analysis"


async def technical_analysis_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Technical Analysis Agent node.

    Reads OHLCV data from market_data state and computes all indicators.
    Caches results to avoid recomputation.
    """
    if state.get("error"):
        return {}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    # ── Check cache ──────────────────────────────────────────────────────────
    cache_key = cache_service.technical_key(ticker)
    cached = await cache_service.get(cache_key)
    if cached:
        logger.info(f"{AGENT_NAME}.cache_hit", ticker=ticker)
        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)
        return {"technical_data": cached, "completed_agents": completed}

    # ── Compute indicators ───────────────────────────────────────────────────
    try:
        market_data = state.get("market_data") or {}
        ohlcv = market_data.get("ohlcv_data", [])

        if not ohlcv:
            raise ValueError("No OHLCV data available for technical analysis.")

        technical_data = tech_tool.compute_all(ohlcv)

        await cache_service.set(cache_key, technical_data, settings.REDIS_TTL_STOCK)

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            rsi=technical_data.get("rsi"),
            trend=technical_data.get("trend"),
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {"technical_data": technical_data, "completed_agents": completed}

    except Exception as exc:
        logger.error(f"{AGENT_NAME}.failed", ticker=ticker, error=str(exc))
        completed = list(state.get("completed_agents", []))
        completed.append(f"{AGENT_NAME}:failed")
        return {
            "technical_data": {
                "technical_score": 0.5,
                "trend": "neutral",
                "signals": ["COMPUTATION_ERROR"],
            },
            "completed_agents": completed,
        }