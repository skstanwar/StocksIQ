"""
Sentiment Agent — analyzes news and financial media for market sentiment.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import structlog
from langchain_openai import ChatOpenAI

from app.config.settings import get_settings
from app.models.state_models import StockAnalysisState
from app.prompts.prediction_prompts import sentiment_prompt

logger = structlog.get_logger(__name__)
settings = get_settings()

AGENT_NAME = "sentiment"

llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    temperature=0.1,
    max_tokens=1024,
    api_key=settings.OPENAI_API_KEY,
)


async def sentiment_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    Sentiment Agent node.

    Uses the news articles collected by the News Agent to perform
    a nuanced sentiment analysis via LLM.
    """
    if state.get("error"):
        return {}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    news_data = state.get("news_data") or {}
    articles = news_data.get("articles", [])

    if not articles:
        logger.warning(f"{AGENT_NAME}.no_data", ticker=ticker)
        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)
        return {
            "sentiment_data": {
                "sentiment": "neutral",
                "score": 0.0,
                "news_sentiment": 0.0,
                "analyst_sentiment": 0.0,
                "sentiment_summary": "Insufficient news data for sentiment analysis.",
            },
            "completed_agents": completed,
        }

    try:
        articles_text = "\n\n".join(
            f"Title: {a['title']}\nBody: {a['body'][:400]}"
            for a in articles[:12]
        )

        chain = sentiment_prompt | llm
        response = await chain.ainvoke(
            {"ticker": ticker, "articles_text": articles_text}
        )

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)

        sentiment_data = {
            "sentiment": parsed.get("sentiment", "neutral"),
            "score": float(parsed.get("score", 0.0)),
            "news_sentiment": float(parsed.get("news_sentiment", 0.0)),
            "analyst_sentiment": float(parsed.get("analyst_sentiment", 0.0)),
            "social_sentiment": float(parsed.get("social_sentiment", 0.0)),
            "sentiment_summary": parsed.get("sentiment_summary", ""),
        }

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            sentiment=sentiment_data["sentiment"],
            score=sentiment_data["score"],
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {"sentiment_data": sentiment_data, "completed_agents": completed}

    except Exception as exc:
        logger.error(f"{AGENT_NAME}.failed", ticker=ticker, error=str(exc))
        completed = list(state.get("completed_agents", []))
        completed.append(f"{AGENT_NAME}:failed")
        return {
            "sentiment_data": {
                "sentiment": "neutral",
                "score": 0.0,
                "news_sentiment": 0.0,
                "analyst_sentiment": 0.0,
                "sentiment_summary": "Sentiment analysis failed.",
            },
            "completed_agents": completed,
        }