"""
Fundamental Agent — analyzes financial ratios and business health.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import structlog
from langchain_openai import ChatOpenAI

from app.config.settings import get_settings
from app.models.state_models import StockAnalysisState
from app.prompts.prediction_prompts import fundamental_prompt
from app.tools.yahoo_finance_tool import YahooFinanceTool

logger = structlog.get_logger(__name__)
settings = get_settings()

AGENT_NAME = "fundamental"

llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    temperature=0.1,
    max_tokens=1500,
    api_key=settings.OPENAI_API_KEY,
)

yf_tool = YahooFinanceTool()


async def fundamental_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Fundamental Agent node.

    Fetches financial ratios from Yahoo Finance and uses an LLM
    to score and classify the company's fundamental health.
    """
    if state.get("error"):
        return {}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    # ── Fetch fundamentals ────────────────────────────────────────────────────
    try:
        fundamentals = await yf_tool.get_fundamentals(ticker)
    except Exception as exc:
        logger.warning(f"{AGENT_NAME}.fetch_warning", ticker=ticker, error=str(exc))
        fundamentals = {}

    market_data = state.get("market_data") or {}

    # ── LLM analysis ──────────────────────────────────────────────────────────
    try:
        chain = fundamental_prompt | llm
        response = await chain.ainvoke(
            {
                "ticker": ticker,
                "pe_ratio": fundamentals.get("pe_ratio", "N/A"),
                "forward_pe": fundamentals.get("forward_pe", "N/A"),
                "peg_ratio": fundamentals.get("peg_ratio", "N/A"),
                "eps": fundamentals.get("eps", "N/A"),
                "revenue_growth": fundamentals.get("revenue_growth", "N/A"),
                "earnings_growth": fundamentals.get("earnings_growth", "N/A"),
                "debt_to_equity": fundamentals.get("debt_to_equity", "N/A"),
                "roe": fundamentals.get("roe", "N/A"),
                "roa": fundamentals.get("roa", "N/A"),
                "free_cash_flow": fundamentals.get("free_cash_flow", "N/A"),
                "profit_margin": fundamentals.get("profit_margin", "N/A"),
                "gross_margin": fundamentals.get("gross_margin", "N/A"),
                "current_ratio": fundamentals.get("current_ratio", "N/A"),
                "price_to_book": fundamentals.get("price_to_book", "N/A"),
                "sector": market_data.get("sector", "Unknown"),
                "industry": market_data.get("industry", "Unknown"),
            }
        )

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)

        fundamental_data = {
            **fundamentals,
            "fundamental_score": float(parsed.get("fundamental_score", 0.5)),
            "valuation": parsed.get("valuation", "fairly_valued"),
            "fundamental_summary": parsed.get("fundamental_summary", ""),
            "strengths": parsed.get("strengths", []),
            "weaknesses": parsed.get("weaknesses", []),
        }

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            score=fundamental_data["fundamental_score"],
            valuation=fundamental_data["valuation"],
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {"fundamental_data": fundamental_data, "completed_agents": completed}

    except Exception as exc:
        logger.error(f"{AGENT_NAME}.failed", ticker=ticker, error=str(exc))
        completed = list(state.get("completed_agents", []))
        completed.append(f"{AGENT_NAME}:failed")
        return {
            "fundamental_data": {
                **fundamentals,
                "fundamental_score": 0.5,
                "valuation": "fairly_valued",
                "fundamental_summary": "Fundamental analysis unavailable.",
            },
            "completed_agents": completed,
        }