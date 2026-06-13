"""
Unit tests for the Market Data Agent.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents.market_data_agent import market_data_node


@pytest.mark.asyncio
class TestMarketDataAgent:

    async def test_returns_market_data_on_success(self, mock_yfinance_data):
        """Agent should populate market_data in state on success."""
        state = {
            "ticker": "AAPL",
            "request_id": "test-123",
            "completed_agents": [],
            "data_sources": [],
            "error": None,
        }

        with (
            patch("app.agents.market_data_agent.cache_service") as mock_cache,
            patch("app.agents.market_data_agent.yf_tool") as mock_tool,
        ):
            mock_cache.get = AsyncMock(return_value=None)
            mock_cache.set = AsyncMock(return_value=True)
            mock_cache.stock_key = MagicMock(return_value="stock:data:AAPL")

            mock_tool.get_stock_data = AsyncMock(return_value=mock_yfinance_data)
            mock_tool.get_historical_data = AsyncMock(
                return_value=mock_yfinance_data["ohlcv_data"]
            )

            result = await market_data_node(state)

        assert "market_data" in result
        assert result["market_data"]["current_price"] == 185.50
        assert "market_data" in result["completed_agents"]

    async def test_returns_from_cache(self, mock_yfinance_data):
        """Agent should return cached data without fetching from yfinance."""
        state = {
            "ticker": "AAPL",
            "request_id": "test-123",
            "completed_agents": [],
            "data_sources": [],
            "error": None,
        }

        with patch("app.agents.market_data_agent.cache_service") as mock_cache:
            mock_cache.get = AsyncMock(return_value=mock_yfinance_data)
            mock_cache.stock_key = MagicMock(return_value="stock:data:AAPL")

            result = await market_data_node(state)

        assert result["market_data"]["current_price"] == 185.50
        assert "yahoo_finance_cache" in result["data_sources"]

    async def test_skips_on_prior_error(self):
        """Agent should return empty dict if upstream error exists."""
        state = {
            "ticker": "AAPL",
            "error": "Supervisor failed: invalid ticker",
            "completed_agents": [],
        }
        result = await market_data_node(state)
        assert result == {}

    async def test_handles_yfinance_failure_gracefully(self):
        """Agent should set error state on yfinance failure."""
        state = {
            "ticker": "INVALID123",
            "request_id": "test-456",
            "completed_agents": [],
            "data_sources": [],
            "error": None,
        }

        with (
            patch("app.agents.market_data_agent.cache_service") as mock_cache,
            patch("app.agents.market_data_agent.yf_tool") as mock_tool,
        ):
            mock_cache.get = AsyncMock(return_value=None)
            mock_cache.stock_key = MagicMock(return_value="stock:data:INVALID123")
            mock_tool.get_stock_data = AsyncMock(
                side_effect=ValueError("Ticker not found")
            )

            result = await market_data_node(state)

        assert result["market_data"] is None
        assert result["error"] is not None
        assert result["error_agent"] == "market_data"