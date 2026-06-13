"""
Application settings using Pydantic v2 BaseSettings.
All configuration is loaded from environment variables or .env file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Stock Prediction AI platform."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Application ──────────────────────────────────────────────────────────
    APP_NAME: str = "Stock Prediction AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: str = "production"

    # ── OpenAI ───────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)
    OPENAI_MAX_TOKENS: int = Field(default=4096, ge=256, le=16384)

    # ── LangSmith ────────────────────────────────────────────────────────────
    LANGCHAIN_TRACING_V2: bool = True
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "stock-prediction-ai"
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"

    # ── NewsAPI.ai ───────────────────────────────────────────────────────────
    NEWSAPI_KEY: str
    NEWSAPI_BASE_URL: str = "https://eventregistry.org/api/v1"
    NEWSAPI_MAX_ARTICLES: int = 20

    # ── PostgreSQL ───────────────────────────────────────────────────────────
    DATABASE_URL: str = (
        "postgresql+asyncpg://stockuser:stockpass@postgres:5432/stockdb"
    )
    DATABASE_POOL_SIZE: int = 10
    DATABASE_MAX_OVERFLOW: int = 20

    # ── Redis ─────────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://redis:6379/0"
    REDIS_TTL_STOCK: int = 300        # 5 minutes
    REDIS_TTL_NEWS: int = 1800        # 30 minutes
    REDIS_TTL_PREDICTION: int = 3600  # 1 hour

    # ── API Security ──────────────────────────────────────────────────────────
    API_KEY_HEADER: str = "X-API-Key"
    API_KEYS: List[str] = Field(default_factory=list)
    RATE_LIMIT_PER_MINUTE: int = 100

    # ── Prometheus ────────────────────────────────────────────────────────────
    PROMETHEUS_PORT: int = 8001

    @field_validator("ENVIRONMENT")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        """Ensure environment is one of the allowed values."""
        allowed = {"development", "staging", "production", "testing"}
        if v not in allowed:
            raise ValueError(f"ENVIRONMENT must be one of: {allowed}")
        return v

    def configure_langsmith(self) -> None:
        """Set LangSmith environment variables for tracing."""
        os.environ["LANGCHAIN_TRACING_V2"] = str(self.LANGCHAIN_TRACING_V2).lower()
        os.environ["LANGCHAIN_API_KEY"] = self.LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_PROJECT"] = self.LANGCHAIN_PROJECT
        os.environ["LANGCHAIN_ENDPOINT"] = self.LANGCHAIN_ENDPOINT


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()