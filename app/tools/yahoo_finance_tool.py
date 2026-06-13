"""
Yahoo Finance tool — fetches live and historical stock data using yfinance.
All network calls are wrapped with retry logic.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import structlog
import yfinance as yf
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = structlog.get_logger(__name__)


class YahooFinanceTool:
    """
    Async-compatible wrapper for yfinance.
    yfinance is synchronous, so all calls run in a thread pool executor.
    """

    def __init__(self) -> None:
        self._loop = asyncio.get_event_loop

    # ── Public API ──────────────────────────────────────────────────────────

    async def get_stock_data(self, ticker: str) -> Dict[str, Any]:
        """
        Fetch current stock data including price, volume, market cap,
        and basic info from Yahoo Finance.
        """
        return await asyncio.get_event_loop().run_in_executor(
            None, self._fetch_stock_data, ticker
        )

    async def get_historical_data(
        self,
        ticker: str,
        period: str = "1y",
        interval: str = "1d",
    ) -> List[Dict[str, Any]]:
        """
        Fetch OHLCV historical data for technical analysis.

        Args:
            ticker: Stock symbol
            period: Data period (e.g., "6mo", "1y", "2y")
            interval: Bar interval (e.g., "1d", "1wk")
        """
        return await asyncio.get_event_loop().run_in_executor(
            None, self._fetch_historical_data, ticker, period, interval
        )

    async def get_fundamentals(self, ticker: str) -> Dict[str, Any]:
        """Fetch fundamental financial data."""
        return await asyncio.get_event_loop().run_in_executor(
            None, self._fetch_fundamentals, ticker
        )

    # ── Internal sync methods ────────────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _fetch_stock_data(self, ticker: str) -> Dict[str, Any]:
        """Synchronous yfinance data fetch with retry."""
        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            if not info or "regularMarketPrice" not in info:
                raise ValueError(f"No data found for ticker: {ticker}")

            current_price = (
                info.get("regularMarketPrice")
                or info.get("currentPrice")
                or info.get("previousClose", 0.0)
            )

            return {
                "current_price": float(current_price or 0),
                "open_price": float(info.get("regularMarketOpen") or info.get("open", 0)),
                "high_price": float(info.get("regularMarketDayHigh") or info.get("dayHigh", 0)),
                "low_price": float(info.get("regularMarketDayLow") or info.get("dayLow", 0)),
                "volume": int(info.get("regularMarketVolume") or info.get("volume", 0)),
                "market_cap": float(info.get("marketCap") or 0),
                "price_change": float(info.get("regularMarketChange") or 0),
                "price_change_pct": float(
                    info.get("regularMarketChangePercent") or 0
                ),
                "fifty_two_week_high": float(info.get("fiftyTwoWeekHigh") or 0),
                "fifty_two_week_low": float(info.get("fiftyTwoWeekLow") or 0),
                "avg_volume": int(info.get("averageVolume") or 0),
                "beta": float(info.get("beta") or 0),
                "currency": str(info.get("currency", "USD")),
                "exchange": str(info.get("exchange", "")),
                "company_name": str(info.get("longName") or info.get("shortName", ticker)),
                "sector": str(info.get("sector", "Unknown")),
                "industry": str(info.get("industry", "Unknown")),
            }
        except Exception as exc:
            logger.error("yfinance.fetch_failed", ticker=ticker, error=str(exc))
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _fetch_historical_data(
        self, ticker: str, period: str, interval: str
    ) -> List[Dict[str, Any]]:
        """Synchronous historical OHLCV fetch."""
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period, interval=interval)

            if hist.empty:
                raise ValueError(f"No historical data found for: {ticker}")

            hist.reset_index(inplace=True)
            records: List[Dict[str, Any]] = []

            for _, row in hist.iterrows():
                records.append(
                    {
                        "date": str(row.get("Date", row.get("Datetime", ""))),
                        "open": float(row["Open"]) if not pd.isna(row["Open"]) else None,
                        "high": float(row["High"]) if not pd.isna(row["High"]) else None,
                        "low": float(row["Low"]) if not pd.isna(row["Low"]) else None,
                        "close": float(row["Close"]) if not pd.isna(row["Close"]) else None,
                        "volume": int(row["Volume"]) if not pd.isna(row["Volume"]) else 0,
                    }
                )

            return records
        except Exception as exc:
            logger.error("yfinance.history_failed", ticker=ticker, error=str(exc))
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _fetch_fundamentals(self, ticker: str) -> Dict[str, Any]:
        """Synchronous fundamental data fetch."""
        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            def safe_float(key: str) -> Optional[float]:
                val = info.get(key)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    return None
                try:
                    return float(val)
                except (TypeError, ValueError):
                    return None

            return {
                "pe_ratio": safe_float("trailingPE"),
                "forward_pe": safe_float("forwardPE"),
                "peg_ratio": safe_float("pegRatio"),
                "eps": safe_float("trailingEps"),
                "revenue_growth": safe_float("revenueGrowth"),
                "earnings_growth": safe_float("earningsGrowth"),
                "debt_to_equity": safe_float("debtToEquity"),
                "roe": safe_float("returnOnEquity"),
                "roa": safe_float("returnOnAssets"),
                "free_cash_flow": safe_float("freeCashflow"),
                "profit_margin": safe_float("profitMargins"),
                "gross_margin": safe_float("grossMargins"),
                "operating_margin": safe_float("operatingMargins"),
                "current_ratio": safe_float("currentRatio"),
                "quick_ratio": safe_float("quickRatio"),
                "price_to_book": safe_float("priceToBook"),
                "enterprise_value": safe_float("enterpriseValue"),
                "total_revenue": safe_float("totalRevenue"),
                "total_debt": safe_float("totalDebt"),
                "total_cash": safe_float("totalCash"),
            }
        except Exception as exc:
            logger.error("yfinance.fundamentals_failed", ticker=ticker, error=str(exc))
            raise