"""
NewsAPI.ai (EventRegistry) tool — fetches and processes financial news articles.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import aiohttp
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config.settings import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


class NewsAPITool:
    """
    Async client for NewsAPI.ai (EventRegistry).
    Fetches financial news articles for stock analysis.
    """

    BASE_URL = "https://eventregistry.org/api/v1"

    def __init__(self) -> None:
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self) -> "NewsAPITool":
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={"Content-Type": "application/json"},
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._session:
            await self._session.close()

    @property
    def session(self) -> aiohttp.ClientSession:
        if not self._session:
            raise RuntimeError("Use NewsAPITool as an async context manager.")
        return self._session

    async def fetch_articles(
        self,
        ticker: str,
        company_name: str = "",
        max_articles: int = 20,
        days_back: int = 7,
    ) -> List[Dict[str, Any]]:
        """
        Fetch recent financial news articles for a given ticker.

        Args:
            ticker: Stock symbol
            company_name: Full company name for better search results
            max_articles: Maximum articles to retrieve
            days_back: How many days back to search

        Returns:
            List of article dicts with title, url, source, date, body
        """
        date_from = (datetime.utcnow() - timedelta(days=days_back)).strftime(
            "%Y-%m-%d"
        )
        date_to = datetime.utcnow().strftime("%Y-%m-%d")

        # Build search keywords
        keywords = [ticker]
        if company_name:
            keywords.append(company_name)

        payload: Dict[str, Any] = {
            "action": "getArticles",
            "keyword": " OR ".join(keywords),
            "keywordLoc": "title",
            "lang": "eng",
            "dateStart": date_from,
            "dateEnd": date_to,
            "articlesPage": 1,
            "articlesCount": max_articles,
            "articlesSortBy": "date",
            "articlesSortByAsc": False,
            "dataType": ["news", "blog"],
            "forceMaxDataTimeWindow": 31,
            "resultType": "articles",
            "categoryNewsScopeMode": "equal",
            "apiKey": settings.NEWSAPI_KEY,
        }

        try:
            return await self._post_articles(payload)
        except Exception as exc:
            logger.error("newsapi.fetch_failed", ticker=ticker, error=str(exc))
            return []

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=False,
    )
    async def _post_articles(
        self, payload: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Execute the NewsAPI.ai HTTP request."""
        async with self.session.post(
            f"{self.BASE_URL}/article/getArticles", json=payload
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()

        articles_data = data.get("articles", {})
        results = articles_data.get("results", [])

        processed: List[Dict[str, Any]] = []
        seen_urls: set[str] = set()

        for art in results:
            url = art.get("url", "")
            if url in seen_urls:
                continue
            seen_urls.add(url)

            processed.append(
                {
                    "title": art.get("title", ""),
                    "url": url,
                    "source": art.get("source", {}).get("title", ""),
                    "published_at": art.get("dateTimePub", ""),
                    "body": art.get("body", "")[:2000],  # Truncate for LLM
                    "sentiment": art.get("sentiment"),
                    "categories": [
                        c.get("label", "") for c in art.get("categories", [])
                    ],
                }
            )

        logger.info(
            "newsapi.articles_fetched",
            count=len(processed),
            total=articles_data.get("totalResults", 0),
        )
        return processed