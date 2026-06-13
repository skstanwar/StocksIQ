"""
Redis caching service with serialization and TTL management.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import redis.asyncio as aioredis
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config.settings import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


class CacheService:
    """
    Async Redis cache wrapper.
    Supports get/set/delete with automatic JSON serialization.
    """

    def __init__(self) -> None:
        self._client: Optional[aioredis.Redis] = None  # type: ignore[type-arg]

    async def connect(self) -> None:
        """Initialize Redis connection pool."""
        self._client = await aioredis.from_url(
            settings.REDIS_URL,
            encoding="utf-8",
            decode_responses=True,
            max_connections=20,
        )
        logger.info("redis.connected", url=settings.REDIS_URL)

    async def disconnect(self) -> None:
        """Close Redis connection."""
        if self._client:
            await self._client.close()
            logger.info("redis.disconnected")

    @property
    def client(self) -> aioredis.Redis:  # type: ignore[type-arg]
        if not self._client:
            raise RuntimeError("Redis not connected. Call connect() first.")
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.1, max=2),
    )
    async def get(self, key: str) -> Optional[Any]:
        """Retrieve and deserialize a cached value."""
        try:
            raw = await self.client.get(key)
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            logger.warning("redis.get.failed", key=key, error=str(exc))
            return None

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.1, max=2),
    )
    async def set(self, key: str, value: Any, ttl: int) -> bool:
        """Serialize and cache a value with TTL in seconds."""
        try:
            serialized = json.dumps(value, default=str)
            await self.client.setex(key, ttl, serialized)
            logger.debug("redis.set", key=key, ttl=ttl)
            return True
        except Exception as exc:
            logger.warning("redis.set.failed", key=key, error=str(exc))
            return False

    async def delete(self, key: str) -> bool:
        """Delete a cache entry."""
        try:
            await self.client.delete(key)
            return True
        except Exception as exc:
            logger.warning("redis.delete.failed", key=key, error=str(exc))
            return False

    async def exists(self, key: str) -> bool:
        """Check if a cache key exists."""
        return bool(await self.client.exists(key))

    async def health_check(self) -> bool:
        """Verify Redis is reachable."""
        try:
            return await self.client.ping()
        except Exception:
            return False

    # ── Key builders ────────────────────────────────────────────────────────
    @staticmethod
    def stock_key(ticker: str) -> str:
        return f"stock:data:{ticker.upper()}"

    @staticmethod
    def news_key(ticker: str) -> str:
        return f"news:articles:{ticker.upper()}"

    @staticmethod
    def prediction_key(ticker: str) -> str:
        return f"prediction:latest:{ticker.upper()}"

    @staticmethod
    def technical_key(ticker: str) -> str:
        return f"technical:indicators:{ticker.upper()}"


# Module-level singleton
cache_service = CacheService()