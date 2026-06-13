"""
Unit tests for the Technical Analysis Agent and TechnicalIndicatorsTool.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents.technical_analysis_agent import technical_analysis_node
from app.tools.technical_indicators_tool import TechnicalIndicatorsTool


class TestTechnicalIndicatorsTool:

    def _generate_ohlcv(self, n: int = 252) -> list:
        """Generate synthetic OHLCV data."""
        import random
        price = 150.0
        records = []
        for i in range(n):
            change = random.uniform(-3, 3)
            open_p = price
            close_p = price + change
            high_p = max(open_p, close_p) + random.uniform(0, 2)
            low_p = min(open_p, close_p) - random.uniform(0, 2)
            records.append({
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": random.randint(1_000_000, 100_000_000),
            })
            price = close_p
        return records

    def test_compute_all_returns_expected_keys(self):
        tool = TechnicalIndicatorsTool()
        data = self._generate_ohlcv(252)
        result = tool.compute_all(data)

        expected_keys = [
            "rsi", "macd", "macd_signal", "macd_histogram",
            "sma_20", "sma_50", "sma_200", "ema_20", "ema_50",
            "bb_upper", "bb_middle", "bb_lower", "bb_width",
            "atr", "obv", "technical_score", "trend", "signals",
        ]
        for key in expected_keys:
            assert key in result, f"Missing key: {key}"

    def test_insufficient_data_returns_empty_output(self):
        tool = TechnicalIndicatorsTool()
        result = tool.compute_all([])
        assert result["trend"] == "neutral"
        assert result["technical_score"] == 0.5
        assert "INSUFFICIENT_DATA" in result["signals"]

    def test_rsi_in_valid_range(self):
        tool = TechnicalIndicatorsTool()
        data = self._generate_ohlcv(252)
        result = tool.compute_all(data)
        if result["rsi"] is not None:
            assert 0 <= result["rsi"] <= 100

    def test_technical_score_in_unit_range(self):
        tool = TechnicalIndicatorsTool()
        data = self._generate_ohlcv(252)
        result = tool.compute_all(data)
        assert 0.0 <= result["technical_score"] <= 1.0

    def test_trend_is_valid_value(self):
        tool = TechnicalIndicatorsTool()
        data = self._generate_ohlcv(252)
        result = tool.compute_all(data)
        assert result["trend"] in {"bullish", "bearish", "neutral"}


@pytest.mark.asyncio
class TestTechnicalAnalysisAgent:

    async def test_computes_indicators_from_state(self, sample_state, mock_technical_data):
        with (
            patch("app.agents.technical_analysis_agent.cache_service") as mock_cache,
            patch("app.agents.technical_analysis_agent.tech_tool") as mock_tool,
        ):
            mock_cache.get = AsyncMock(return_value=None)
            mock_cache.set = AsyncMock(return_value=True)
            mock_cache.technical_key = MagicMock(return_value="technical:indicators:AAPL")
            mock_tool.compute_all = MagicMock(return_value=mock_technical_data)

            result = await technical_analysis_node(sample_state)

        assert result["technical_data"]["rsi"] == 58.42
        assert result["technical_data"]["trend"] == "bullish"
        assert "technical_analysis" in result["completed_agents"]

    async def test_skips_on_error(self):
        state = {"ticker": "AAPL", "error": "Prior error", "completed_agents": []}
        result = await technical_analysis_node(state)
        assert result == {}