"""
Investment Thesis Agent — generates the final human-readable research note.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Dict

import structlog
from langchain_openai import ChatOpenAI

from app.config.settings import get_settings
from app.models.state_models import StockAnalysisState
from app.prompts.prediction_prompts import thesis_prompt

logger = structlog.get_logger(__name__)
settings = get_settings()

AGENT_NAME = "investment_thesis"

llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    temperature=0.3,   # Slightly higher for more natural writing
    max_tokens=2000,
    api_key=settings.OPENAI_API_KEY,
)


async def investment_thesis_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Investment Thesis Agent node.

    This is the terminal agent in the workflow.
    It reads all prior agent outputs and composes a structured,
    professional investment research note.
    """
    if state.get("error"):
        return {"workflow_status": "failed"}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    mkt = state.get("market_data") or {}
    tech = state.get("technical_data") or {}
    news = state.get("news_data") or {}
    sent = state.get("sentiment_data") or {}
    fund = state.get("fundamental_data") or {}
    macro = state.get("macro_data") or {}
    pred = state.get("prediction") or {}
    risk = state.get("risk_assessment") or {}

    try:
        chain = thesis_prompt | llm
        response = await chain.ainvoke(
            {
                "ticker": ticker,
                "company_name": mkt.get("company_name", ticker),
                "current_price": mkt.get("current_price", "N/A"),
                "direction": pred.get("direction", "neutral"),
                "confidence_score": float(pred.get("confidence_score", 0.5)),
                "risk_level": risk.get("risk_level", "medium"),
                "technical_summary": (
                    f"RSI: {tech.get('rsi', 'N/A')}, "
                    f"Trend: {tech.get('trend', 'N/A')}, "
                    f"Score: {tech.get('technical_score', 'N/A')}"
                ),
                "fundamental_summary": fund.get("fundamental_summary", "N/A"),
                "sentiment_summary": sent.get("sentiment_summary", "N/A"),
                "macro_summary": macro.get("macro_summary", "N/A"),
                "key_drivers": pred.get("key_drivers", []),
                "risks": pred.get("risks", []),
                "reasoning": pred.get("reasoning", "N/A"),
            }
        )

        thesis_text = response.content.strip()

        # Build the complete final report
        final_report = {
            "ticker": ticker,
            "company_name": mkt.get("company_name", ticker),
            "analysis_timestamp": state.get("analysis_timestamp"),
            "current_price": mkt.get("current_price"),
            "direction": pred.get("direction", "neutral"),
            "confidence_score": pred.get("confidence_score", 0.5),
            "one_day_forecast": pred.get("one_day_forecast", {}),
            "one_week_forecast": pred.get("one_week_forecast", {}),
            "one_month_forecast": pred.get("one_month_forecast", {}),
            "technical_score": tech.get("technical_score"),
            "news_score": news.get("news_score"),
            "fundamental_score": fund.get("fundamental_score"),
            "macro_score": macro.get("macro_score"),
            "risk_level": risk.get("risk_level"),
            "risk_score": risk.get("risk_score"),
            "warnings": risk.get("warnings", []),
            "investment_thesis": thesis_text,
            "key_drivers": pred.get("key_drivers", []),
            "risks": pred.get("risks", []),
            "composite_score": pred.get("composite_score"),
            "completed_agents": state.get("completed_agents", []),
            "data_sources": state.get("data_sources", []),
        }

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            direction=pred.get("direction"),
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {
            "investment_thesis": thesis_text,
            "final_report": final_report,
            "workflow_status": "completed",
            "completed_agents": completed,
        }

    except Exception as exc:
        logger.error(f"{AGENT_NAME}.failed", ticker=ticker, error=str(exc))
        completed = list(state.get("completed_agents", []))
        completed.append(f"{AGENT_NAME}:failed")
        return {
            "investment_thesis": "Investment thesis generation failed.",
            "final_report": {"error": str(exc)},
            "workflow_status": "partial",
            "completed_agents": completed,
        }