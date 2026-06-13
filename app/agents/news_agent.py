"""
News Agent — fetches and summarizes financial news using NewsAPI.ai + LLM.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import structlog
from langchain_openai import ChatOpenAI

from app.config.settings import get_settings
from app.models.state_models import StockAnalysisState
from app.prompts.prediction_prompts import news_prompt
from app.services.cache_service import cache_service
from app.tools.news_api_tool import NewsAPITool

logger = structlog.get_logger(__name__)
settings = get_settings()

AGENT_NAME = "news"

llm = ChatOpenAI(
    model=settings.OPENAI_MODEL,
    temperature=0.1,
    max_tokens=2048,
    api_key=settings.OPENAI_API_KEY,
)


async def news_node(state: StockAnalysisState) -> Dict[str, Any]:
    """
    News Agent node.

    Fetches articles from NewsAPI.ai, deduplicates them, and uses an LLM
    to summarize, classify, and score the news.
    """
    if state.get("error"):
        return {}

    ticker = state["ticker"]
    start_time = time.time()

    logger.info(f"{AGENT_NAME}.started", ticker=ticker)

    # ── Check cache ──────────────────────────────────────────────────────────
    cache_key = cache_service.news_key(ticker)
    cached = await cache_service.get(cache_key)
    if cached:
        logger.info(f"{AGENT_NAME}.cache_hit", ticker=ticker)
        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)
        return {
            "news_data": cached,
            "completed_agents": completed,
            "data_sources": list(state.get("data_sources", [])) + ["news_cache"],
        }

    # ── Fetch articles ────────────────────────────────────────────────────────
    company_name = ""
    if state.get("market_data"):
        company_name = state["market_data"].get("company_name", "")  # type: ignore[index]

    try:
        async with NewsAPITool() as news_tool:
            articles = await news_tool.fetch_articles(
                ticker=ticker,
                company_name=company_name,
                max_articles=settings.NEWSAPI_MAX_ARTICLES,
            )
    except Exception as exc:
        logger.warning(f"{AGENT_NAME}.fetch_warning", error=str(exc))
        articles = []

    if not articles:
        logger.warning(f"{AGENT_NAME}.no_articles", ticker=ticker)
        news_data = {
            "articles": [],
            "news_summary": "No recent news articles found.",
            "positive_news": [],
            "negative_news": [],
            "neutral_news": [],
            "catalysts": [],
            "news_score": 0.5,
            "article_count": 0,
        }
        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)
        return {"news_data": news_data, "completed_agents": completed}

    # ── Summarize with LLM ────────────────────────────────────────────────────
    try:
        articles_text = "\n\n".join(
            f"[{i+1}] {a['title']}\nSource: {a['source']} | Date: {a['published_at']}\n{a['body'][:500]}"
            for i, a in enumerate(articles[:15])
        )

        chain = news_prompt | llm
        response = await chain.ainvoke(
            {"ticker": ticker, "articles_text": articles_text}
        )

        raw = response.content.strip()
        # Strip markdown code blocks if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)

        news_data = {
            "articles": articles,
            "article_count": len(articles),
            "news_summary": parsed.get("news_summary", ""),
            "positive_news": parsed.get("positive_news", []),
            "negative_news": parsed.get("negative_news", []),
            "neutral_news": parsed.get("neutral_news", []),
            "catalysts": parsed.get("catalysts", []),
            "news_score": float(parsed.get("news_score", 0.5)),
        }

        await cache_service.set(cache_key, news_data, settings.REDIS_TTL_NEWS)

        elapsed = round((time.time() - start_time) * 1000, 2)
        logger.info(
            f"{AGENT_NAME}.completed",
            ticker=ticker,
            articles=len(articles),
            score=news_data["news_score"],
            elapsed_ms=elapsed,
        )

        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)

        return {
            "news_data": news_data,
            "completed_agents": completed,
            "data_sources": list(state.get("data_sources", [])) + ["newsapi_ai"],
        }

    except (json.JSONDecodeError, KeyError) as exc:
        logger.warning(f"{AGENT_NAME}.llm_parse_error", error=str(exc))
        news_data = {
            "articles": articles,
            "article_count": len(articles),
            "news_summary": "News analysis unavailable due to parsing error.",
            "positive_news": [],
            "negative_news": [],
            "neutral_news": [],
            "catalysts": [],
            "news_score": 0.5,
        }
        completed = list(state.get("completed_agents", []))
        completed.append(AGENT_NAME)
        return {"news_data": news_data, "completed_agents": completed}