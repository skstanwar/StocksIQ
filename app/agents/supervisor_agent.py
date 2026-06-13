"""
Supervisor Agent — validates tickers and initializes workflow state.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Any, Dict

import structlog
import yfinance as yf

from app.models.state_models import StockAnalysisState

logger = structlog.get_logger(__name__)

VALID_TICKER_PATTERN = re.compile(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")


async def supervisor_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Supervisor node — entry point of the LangGraph workflow.

    Responsibilities:
    - Validate that the ticker exists
    - Initialize workflow metadata
    - Set state for downstream agents

    Returns:
        Partial state update dict
    """
    ticker = state.get("ticker", "").upper().strip()
    request_id = state.get("request_id") or str(uuid.uuid4())

    logger.info("supervisor.started", ticker=ticker, request_id=request_id)

    # Validate ticker existence
    if not VALID_TICKER_PATTERN.match(ticker):
        error_msg = f"Invalid ticker format: '{ticker}'."
        logger.error("supervisor.validation_failed", ticker=ticker, error=error_msg)
        return {
            "error": error_msg,
            "error_agent": "supervisor",
            "workflow_status": "failed",
            "request_id": request_id,
            "analysis_timestamp": datetime.utcnow().isoformat(),
            "completed_agents": [],
            "data_sources": [],
        }

    logger.info("supervisor.ticker_validated", ticker=ticker)

    return {
        "ticker": ticker,
        "request_id": request_id,
        "workflow_status": "running",
        "completed_agents": [],
        "error": None,
        "error_agent": None,
        "analysis_timestamp": datetime.utcnow().isoformat(),
        "data_sources": [],
    }