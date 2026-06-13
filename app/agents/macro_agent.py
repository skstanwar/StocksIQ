"""
Macro Agent — analyzes macroeconomic conditions and market environment.
"""

from __future__ import annotations

import time
from typing import Any, Dict

import structlog

from app.models.state_models import StockAnalysisState
from app.tools.macro_data_tool import MacroDataTool

logger = structlog.get_logger(__name__)

AGENT_NAME = "macro"
macro_tool = MacroDataTool()


async def macro_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Macro Agent node.

    Fetches macroeconomic data (VIX, treasury yields, S&P 500 trend)
    and computes an overall macro environment score.
    """
    if state.get("error"):
        return {}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    sector = None
    if state.get("market_data"):
        sector = state["market_data"].get("sector")  # type: ignore[index]

    try:
        macro_data = await macro_tool.fetch_macro_data(sector=sector)

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            score=macro_data.get("macro_score"),
            environment=macro_data.get("macro_environment"),
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {
            "macro_data": macro_data,
            "completed_agents": completed,
            "data_sources": list(state.get("data_sources", [])) + ["yahoo_finance_macro"],
        }

    except Exception as exc:
        logger.error(f"{AGENT_NAME}.failed", ticker=ticker, error=str(exc))
        completed = list(state.get("completed_agents", []))
        completed.append(f"{AGENT_NAME}:failed")
        return {
            "macro_data": {
                "macro_score": 0.5,
                "macro_environment": "neutral",
                "macro_summary": "Macro data unavailable.",
                "vix_level": None,
                "sp500_trend": "neutral",
            },
            "completed_agents": completed,
        }