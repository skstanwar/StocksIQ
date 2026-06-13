"""
Pytest configuration and shared fixtures.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import AsyncClient
from unittest.mock import AsyncMock, MagicMock, patch

from main import app
from app.config.settings import Settings


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"


@pytest.fixture
def mock_settings() -> Settings:
    """Return test settings with dummy API keys."""
    return Settings(
        OPENAI_API_KEY="sk-test-key",
        NEWSAPI_KEY="test-news-key",
        DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/testdb",
        REDIS_URL="redis://localhost:6379/1",
        API_KEYS=["test-api-key"],
        ENVIRONMENT="testing",
    )


@pytest_asyncio.fixture
async def async_client() -> AsyncClient:
    """Async test client for FastAPI."""
    async with AsyncClient(app=app, base_url="http://test") as client:
        yield client


@pytest.fixture
def mock_yfinance_data() -> dict:
    """Sample yfinance data for testing."""
    return {
        "current_price": 185.50,
        "open_price": 183.00,
        "high_price": 186.50,
        "low_price": 182.00,
        "volume": 55_000_000,
        "market_cap": 2_900_000_000_000,
        "price_change": 2.50,
        "price_change_pct": 1.37,
        "fifty_two_week_high": 199.62,
        "fifty_two_week_low": 164.08,
        "avg_volume": 58_000_000,
        "beta": 1.24,
        "currency": "USD",
        "exchange": "NASDAQ",
        "company_name": "Apple Inc.",
        "sector": "Technology",
        "industry": "Consumer Electronics",
        "ohlcv_data": [
            {
                "date": "2024-01-01",
                "open": 180.0,
                "high": 182.0,
                "low": 179.0,
                "close": 181.0,
                "volume": 50000000,
            }
            for _ in range(252)  # One trading year
        ],
    }


@pytest.fixture
def mock_technical_data() -> dict:
    """Sample technical indicator data."""
    return {
        "rsi": 58.42,
        "macd": 1.23,
        "macd_signal": 0.89,
        "macd_histogram": 0.34,
        "sma_20": 182.30,
        "sma_50": 178.50,
        "sma_200": 172.40,
        "ema_20": 183.10,
        "ema_50": 179.20,
        "bb_upper": 190.50,
        "bb_middle": 182.30,
        "bb_lower": 174.10,
        "bb_width": 8.8,
        "atr": 3.25,
        "obv": 1_200_000_000,
        "technical_score": 0.68,
        "trend": "bullish",
        "signals": ["RSI_NEUTRAL", "MACD_BULLISH_CROSSOVER", "GOLDEN_CROSS"],
    }


@pytest.fixture
def sample_state(mock_yfinance_data, mock_technical_data) -> dict:
    """Sample LangGraph state for testing agents."""
    return {
        "ticker": "AAPL",
        "request_id": "test-request-123",
        "workflow_status": "running",
        "completed_agents": ["supervisor", "market_data"],
        "data_sources": ["yahoo_finance"],
        "error": None,
        "error_agent": None,
        "market_data": mock_yfinance_data,
        "technical_data": mock_technical_data,
    }