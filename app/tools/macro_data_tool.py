"""
Macro data tool — fetches macroeconomic indicators using yfinance proxies.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

import structlog
import yfinance as yf

logger = structlog.get_logger(__name__)


def _last_close_price(symbol: str) -> float | None:
    """Return the latest close price from Yahoo Finance if available."""
    try:
        history = yf.Ticker(symbol).history(period="5d")
        if history.empty:
            return None
        close = history["Close"].dropna()
        if close.empty:
            return None
        return float(close.iloc[-1])
    except Exception:
        return None


class MacroDataTool:
    """
    Fetches macroeconomic indicators using publicly available tickers.
    Uses yfinance as the data source for key macro proxies.
    """

    # Macro proxy tickers
    VIX_TICKER = "^VIX"
    SP500_TICKER = "^GSPC"
    TNX_TICKER = "^TNX"   # 10-Year Treasury Yield
    DXY_TICKER = "DX-Y.NYB"  # US Dollar Index

    async def fetch_macro_data(self, sector: Optional[str] = None) -> Dict[str, Any]:
        """
        Fetch key macro indicators asynchronously.

        Returns:
            Dict of macro indicators and assessments
        """
        return await asyncio.get_event_loop().run_in_executor(
            None, self._fetch_macro_sync, sector
        )

    def _fetch_macro_sync(self, sector: Optional[str]) -> Dict[str, Any]:
        """Synchronous macro data fetch."""
        result: Dict[str, Any] = {}

        # VIX (fear index)
        try:
            result["vix_level"] = _last_close_price(self.VIX_TICKER)
        except Exception:
            result["vix_level"] = None

        # 10-Year Treasury Yield
        try:
            result["treasury_yield_10y"] = _last_close_price(self.TNX_TICKER)
        except Exception:
            result["treasury_yield_10y"] = None

        # S&P 500 trend
        try:
            sp500 = yf.Ticker(self.SP500_TICKER)
            sp500_hist = sp500.history(period="1mo")
            if not sp500_hist.empty:
                sp500_return = (
                    sp500_hist["Close"].iloc[-1] / sp500_hist["Close"].iloc[0] - 1
                ) * 100
                result["sp500_1m_return"] = round(float(sp500_return), 2)
                result["sp500_trend"] = "bullish" if sp500_return > 0 else "bearish"
            else:
                result["sp500_trend"] = "neutral"
                result["sp500_1m_return"] = 0.0
        except Exception:
            result["sp500_trend"] = "neutral"
            result["sp500_1m_return"] = 0.0

        # Derive macro environment from VIX and treasury yields
        vix = result.get("vix_level")
        yield_10y = result.get("treasury_yield_10y")

        macro_score = self._compute_macro_score(
            vix=vix,
            treasury_yield=yield_10y,
            sp500_return=result.get("sp500_1m_return", 0.0),
        )

        result["macro_score"] = macro_score
        result["macro_environment"] = self._classify_environment(macro_score)
        result["macro_summary"] = self._build_summary(result)

        return result

    def _compute_macro_score(
        self,
        vix: Optional[float],
        treasury_yield: Optional[float],
        sp500_return: float,
    ) -> float:
        """Score macro environment from 0 (very bad) to 1 (very good)."""
        score = 0.5  # Neutral default

        # VIX contribution (lower VIX = more favorable)
        if vix is not None:
            if vix < 15:
                score += 0.15
            elif vix < 20:
                score += 0.05
            elif vix > 30:
                score -= 0.15
            elif vix > 25:
                score -= 0.05

        # S&P 500 trend contribution
        if sp500_return > 2:
            score += 0.15
        elif sp500_return > 0:
            score += 0.05
        elif sp500_return < -2:
            score -= 0.15
        elif sp500_return < 0:
            score -= 0.05

        # Treasury yield contribution (very high yields = headwind)
        if treasury_yield is not None:
            if treasury_yield > 5.0:
                score -= 0.10
            elif treasury_yield < 3.0:
                score += 0.05

        return round(max(0.0, min(1.0, score)), 4)

    def _classify_environment(self, score: float) -> str:
        if score >= 0.65:
            return "favorable"
        elif score >= 0.40:
            return "neutral"
        return "unfavorable"

    def _build_summary(self, data: Dict[str, Any]) -> str:
        vix = data.get("vix_level")
        yield_10y = data.get("treasury_yield_10y")
        sp500 = data.get("sp500_1m_return", 0)

        parts = []
        if vix:
            sentiment = "low" if vix < 20 else "elevated" if vix < 30 else "high"
            parts.append(f"Market volatility (VIX: {vix:.1f}) is {sentiment}.")
        if yield_10y:
            parts.append(f"10-year Treasury yield at {yield_10y:.2f}%.")
        parts.append(
            f"S&P 500 1-month return: {sp500:+.2f}% ({data.get('sp500_trend', 'neutral')})."
        )

        return " ".join(parts)