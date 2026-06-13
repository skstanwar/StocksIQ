"""
Prediction Agent — the core decision engine.
Combines all agent outputs using weighted scoring + LLM reasoning.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import structlog
from langchain_openai import ChatOpenAI

from app.config.settings import get_settings
from app.models.state_models import StockAnalysisState
from app.prompts.prediction_prompts import prediction_prompt

logger = structlog.get_logger(__name__)
settings = get_settings()

AGENT_NAME = "prediction"

# Agent output weights
WEIGHTS = {
    "technical": 0.35,
    "news": 0.25,
    "sentiment": 0.15,
    "fundamental": 0.15,
    "macro": 0.10,
}

llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    temperature=settings.OPENAI_TEMPERATURE,
    max_tokens=settings.OPENAI_MAX_TOKENS,
    api_key=settings.OPENAI_API_KEY,
)


async def prediction_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Prediction Agent node.

    Computes a weighted composite score from all agent outputs and
    invokes the LLM with all available context to generate price forecasts,
    direction classification, and confidence scores.
    """
    if state.get("error"):
        return {}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    # ── Extract scores ────────────────────────────────────────────────────────
    tech = state.get("technical_data") or {}
    news = state.get("news_data") or {}
    sent = state.get("sentiment_data") or {}
    fund = state.get("fundamental_data") or {}
    macro = state.get("macro_data") or {}
    mkt = state.get("market_data") or {}

    technical_score = float(tech.get("technical_score", 0.5))
    news_score = float(news.get("news_score", 0.5))

    # Normalize sentiment score from [-1, 1] → [0, 1]
    raw_sentiment = float(sent.get("score", 0.0))
    sentiment_score = (raw_sentiment + 1.0) / 2.0

    fundamental_score = float(fund.get("fundamental_score", 0.5))
    macro_score = float(macro.get("macro_score", 0.5))

    # ── Weighted composite ────────────────────────────────────────────────────
    composite = (
        technical_score * WEIGHTS["technical"]
        + news_score * WEIGHTS["news"]
        + sentiment_score * WEIGHTS["sentiment"]
        + fundamental_score * WEIGHTS["fundamental"]
        + macro_score * WEIGHTS["macro"]
    )
    composite = round(composite, 4)

    weight_breakdown = {
        "technical": round(technical_score * WEIGHTS["technical"], 4),
        "news": round(news_score * WEIGHTS["news"], 4),
        "sentiment": round(sentiment_score * WEIGHTS["sentiment"], 4),
        "fundamental": round(fundamental_score * WEIGHTS["fundamental"], 4),
        "macro": round(macro_score * WEIGHTS["macro"], 4),
    }

    current_price = float(mkt.get("current_price", 0))

    # ── LLM prediction ────────────────────────────────────────────────────────
    try:
        chain = prediction_prompt | llm
        response = await chain.ainvoke(
            {
                "ticker": ticker,
                "current_price": current_price,
                "technical_score": technical_score,
                "trend": tech.get("trend", "neutral"),
                "rsi": tech.get("rsi", "N/A"),
                "macd": tech.get("macd", "N/A"),
                "macd_signal": tech.get("macd_signal", "N/A"),
                "sma_20": tech.get("sma_20", "N/A"),
                "sma_50": tech.get("sma_50", "N/A"),
                "sma_200": tech.get("sma_200", "N/A"),
                "bb_upper": tech.get("bb_upper", "N/A"),
                "bb_lower": tech.get("bb_lower", "N/A"),
                "atr": tech.get("atr", "N/A"),
                "signals": tech.get("signals", []),
                "news_score": news_score,
                "news_summary": news.get("news_summary", "N/A"),
                "positive_news": news.get("positive_news", []),
                "negative_news": news.get("negative_news", []),
                "catalysts": news.get("catalysts", []),
                "sentiment": sent.get("sentiment", "neutral"),
                "sentiment_score": sentiment_score,
                "fundamental_score": fundamental_score,
                "valuation": fund.get("valuation", "N/A"),
                "pe_ratio": fund.get("pe_ratio", "N/A"),
                "eps": fund.get("eps", "N/A"),
                "revenue_growth": fund.get("revenue_growth", "N/A"),
                "debt_to_equity": fund.get("debt_to_equity", "N/A"),
                "roe": fund.get("roe", "N/A"),
                "profit_margin": fund.get("profit_margin", "N/A"),
                "macro_score": macro_score,
                "macro_environment": macro.get("macro_environment", "neutral"),
                "vix_level": macro.get("vix_level", "N/A"),
                "sp500_trend": macro.get("sp500_trend", "neutral"),
                "tech_weighted": weight_breakdown["technical"],
                "news_weighted": weight_breakdown["news"],
                "sentiment_weighted": weight_breakdown["sentiment"],
                "fundamental_weighted": weight_breakdown["fundamental"],
                "macro_weighted": weight_breakdown["macro"],
                "composite_score": composite,
            }
        )

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)

        prediction_data = {
            "direction": parsed.get("direction", "neutral"),
            "one_day_forecast": parsed.get("one_day_forecast", {}),
            "one_week_forecast": parsed.get("one_week_forecast", {}),
            "one_month_forecast": parsed.get("one_month_forecast", {}),
            "confidence_score": float(parsed.get("confidence_score", 0.5)),
            "key_drivers": parsed.get("key_drivers", []),
            "risks": parsed.get("risks", []),
            "reasoning": parsed.get("reasoning", ""),
            "composite_score": composite,
            "weight_breakdown": weight_breakdown,
        }

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            direction=prediction_data["direction"],
            confidence=prediction_data["confidence_score"],
            composite=composite,
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {"prediction": prediction_data, "completed_agents": completed}

    except Exception as exc:
        logger.error(f"{AGENT_NAME}.failed", ticker=ticker, error=str(exc))
        # Fallback: use composite score to determine direction
        direction = "bullish" if composite > 0.55 else "bearish" if composite < 0.45 else "neutral"
        completed = list(state.get("completed_agents", []))
        completed.append(f"{AGENT_NAME}:partial")
        return {
            "prediction": {
                "direction": direction,
                "one_day_forecast": {},
                "one_week_forecast": {},
                "one_month_forecast": {},
                "confidence_score": composite,
                "key_drivers": [],
                "risks": ["LLM analysis failed"],
                "reasoning": "Composite score based fallback prediction.",
                "composite_score": composite,
                "weight_breakdown": weight_breakdown,
            },
            "completed_agents": completed,
        }