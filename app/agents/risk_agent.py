"""
Risk Agent — evaluates trade risk based on volatility, news, and data quality.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import structlog
from langchain_openai import ChatOpenAI

from app.config.settings import get_settings
from app.models.state_models import StockAnalysisState
from app.prompts.prediction_prompts import risk_prompt

logger = structlog.get_logger(__name__)
settings = get_settings()

AGENT_NAME = "risk"

llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    temperature=0.05,
    max_tokens=1500,
    api_key=settings.OPENAI_API_KEY,
)


async def risk_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Risk Agent node.

    Evaluates risk across four dimensions: volatility, data quality,
    news uncertainty, and market events.
    """
    if state.get("error"):
        return {}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    tech = state.get("technical_data") or {}
    news = state.get("news_data") or {}
    macro = state.get("macro_data") or {}
    pred = state.get("prediction") or {}

    try:
        chain = risk_prompt | llm
        response = await chain.ainvoke(
            {
                "ticker": ticker,
                "technical_score": tech.get("technical_score", 0.5),
                "trend": tech.get("trend", "neutral"),
                "rsi": tech.get("rsi", "N/A"),
                "atr": tech.get("atr", "N/A"),
                "bb_width": tech.get("bb_width", "N/A"),
                "signals": tech.get("signals", []),
                "news_score": news.get("news_score", 0.5),
                "negative_news": news.get("negative_news", []),
                "catalysts": news.get("catalysts", []),
                "vix_level": macro.get("vix_level", "N/A"),
                "macro_environment": macro.get("macro_environment", "neutral"),
                "confidence_score": pred.get("confidence_score", 0.5),
                "direction": pred.get("direction", "neutral"),
            }
        )

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)

        risk_data = {
            "risk_level": parsed.get("risk_level", "medium"),
            "risk_score": float(parsed.get("risk_score", 0.5)),
            "volatility_risk": float(parsed.get("volatility_risk", 0.5)),
            "data_quality_risk": float(parsed.get("data_quality_risk", 0.3)),
            "news_uncertainty_risk": float(parsed.get("news_uncertainty_risk", 0.4)),
            "market_event_risk": float(parsed.get("market_event_risk", 0.4)),
            "warnings": parsed.get("warnings", []),
            "risk_summary": parsed.get("risk_summary", ""),
        }

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            level=risk_data["risk_level"],
            score=risk_data["risk_score"],
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {"risk_assessment": risk_data, "completed_agents": completed}

    except Exception as exc:
        logger.error(f"{AGENT_NAME}.failed", ticker=ticker, error=str(exc))
        completed = list(state.get("completed_agents", []))
        completed.append(f"{AGENT_NAME}:failed")
        return {
            "risk_assessment": {
                "risk_level": "medium",
                "risk_score": 0.5,
                "volatility_risk": 0.5,
                "data_quality_risk": 0.5,
                "news_uncertainty_risk": 0.5,
                "market_event_risk": 0.5,
                "warnings": ["Risk analysis unavailable."],
                "risk_summary": "Unable to compute risk assessment.",
            },
            "completed_agents": completed,
        }