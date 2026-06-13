"""
Technical analysis tool — computes indicators from OHLCV data using the `ta` package.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import structlog
import ta
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import OnBalanceVolumeIndicator

logger = structlog.get_logger(__name__)


class TechnicalIndicatorsTool:
    """
    Compute a full suite of technical indicators from OHLCV data.
    Uses the `ta` library (pure Python, no TA-Lib dependency).
    """

    def compute_all(
        self, ohlcv_records: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Compute all technical indicators from OHLCV records.

        Args:
            ohlcv_records: List of dicts with keys: open, high, low, close, volume

        Returns:
            Dict of indicator values, trend assessment, and signals
        """
        if not ohlcv_records or len(ohlcv_records) < 30:
            logger.warning(
                "technical.insufficient_data", count=len(ohlcv_records or [])
            )
            return self._empty_output()

        df = self._to_dataframe(ohlcv_records)
        if df is None or df.empty:
            return self._empty_output()

        close = df["close"]
        high = df["high"]
        low = df["low"]
        volume = df["volume"]

        # ── Momentum ────────────────────────────────────────────────────────
        rsi_ind = RSIIndicator(close=close, window=14)
        rsi_val = self._last(rsi_ind.rsi())

        macd_ind = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
        macd_val = self._last(macd_ind.macd())
        macd_signal_val = self._last(macd_ind.macd_signal())
        macd_hist_val = self._last(macd_ind.macd_diff())

        # ── Trend ────────────────────────────────────────────────────────────
        sma20_val = self._last(SMAIndicator(close=close, window=20).sma_indicator())
        sma50_val = self._last(SMAIndicator(close=close, window=50).sma_indicator())
        sma200_val = self._last(
            SMAIndicator(close=close, window=min(200, len(df) - 1)).sma_indicator()
        )
        ema20_val = self._last(EMAIndicator(close=close, window=20).ema_indicator())
        ema50_val = self._last(EMAIndicator(close=close, window=50).ema_indicator())

        # ── Volatility ───────────────────────────────────────────────────────
        bb_ind = BollingerBands(close=close, window=20, window_dev=2)
        bb_upper = self._last(bb_ind.bollinger_hband())
        bb_middle = self._last(bb_ind.bollinger_mavg())
        bb_lower = self._last(bb_ind.bollinger_lband())
        bb_width = self._last(bb_ind.bollinger_wband())

        atr_val = self._last(
            AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
        )

        # ── Volume ────────────────────────────────────────────────────────────
        obv_val = self._last(OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume())

        current_price = float(close.iloc[-1])

        # ── Signal generation ────────────────────────────────────────────────
        signals, score = self._generate_signals(
            current_price=current_price,
            rsi=rsi_val,
            macd=macd_val,
            macd_signal=macd_signal_val,
            macd_hist=macd_hist_val,
            sma20=sma20_val,
            sma50=sma50_val,
            sma200=sma200_val,
            ema20=ema20_val,
            bb_upper=bb_upper,
            bb_lower=bb_lower,
        )

        trend = self._determine_trend(
            current_price=current_price,
            sma20=sma20_val,
            sma50=sma50_val,
            sma200=sma200_val,
        )

        return {
            "rsi": rsi_val,
            "macd": macd_val,
            "macd_signal": macd_signal_val,
            "macd_histogram": macd_hist_val,
            "sma_20": sma20_val,
            "sma_50": sma50_val,
            "sma_200": sma200_val,
            "ema_20": ema20_val,
            "ema_50": ema50_val,
            "bb_upper": bb_upper,
            "bb_middle": bb_middle,
            "bb_lower": bb_lower,
            "bb_width": bb_width,
            "atr": atr_val,
            "obv": obv_val,
            "technical_score": round(score, 4),
            "trend": trend,
            "signals": signals,
        }

    # ── Private helpers ──────────────────────────────────────────────────────

    def _to_dataframe(
        self, records: List[Dict[str, Any]]
    ) -> Optional[pd.DataFrame]:
        """Convert OHLCV records to a cleaned DataFrame."""
        try:
            df = pd.DataFrame(records)
            for col in ["open", "high", "low", "close"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["volume"] = pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0)
            df.dropna(subset=["open", "high", "low", "close"], inplace=True)
            df.reset_index(drop=True, inplace=True)
            return df
        except Exception as exc:
            logger.error("technical.dataframe_failed", error=str(exc))
            return None

    @staticmethod
    def _last(series: pd.Series) -> Optional[float]:
        """Safely get the last non-NaN value from a pandas Series."""
        try:
            val = series.dropna().iloc[-1]
            return round(float(val), 6)
        except (IndexError, TypeError, ValueError):
            return None

    def _generate_signals(
        self,
        current_price: float,
        rsi: Optional[float],
        macd: Optional[float],
        macd_signal: Optional[float],
        macd_hist: Optional[float],
        sma20: Optional[float],
        sma50: Optional[float],
        sma200: Optional[float],
        ema20: Optional[float],
        bb_upper: Optional[float],
        bb_lower: Optional[float],
    ) -> tuple[List[str], float]:
        """Generate buy/sell signals and compute a composite technical score."""
        signals: List[str] = []
        score_points: List[float] = []

        # RSI signals
        if rsi is not None:
            if rsi < 30:
                signals.append("RSI_OVERSOLD")
                score_points.append(0.8)
            elif rsi > 70:
                signals.append("RSI_OVERBOUGHT")
                score_points.append(0.2)
            elif 40 <= rsi <= 60:
                signals.append("RSI_NEUTRAL")
                score_points.append(0.5)
            else:
                score_points.append(0.4 if rsi > 50 else 0.6)

        # MACD signals
        if macd is not None and macd_signal is not None:
            if macd > macd_signal:
                signals.append("MACD_BULLISH_CROSSOVER")
                score_points.append(0.7)
            else:
                signals.append("MACD_BEARISH_CROSSOVER")
                score_points.append(0.3)

        # Moving average signals
        if sma50 and sma200:
            if sma50 > sma200:
                signals.append("GOLDEN_CROSS")
                score_points.append(0.75)
            else:
                signals.append("DEATH_CROSS")
                score_points.append(0.25)

        if sma20 and current_price:
            if current_price > sma20:
                signals.append("PRICE_ABOVE_SMA20")
                score_points.append(0.65)
            else:
                signals.append("PRICE_BELOW_SMA20")
                score_points.append(0.35)

        # Bollinger Band signals
        if bb_upper and bb_lower and current_price:
            if current_price >= bb_upper:
                signals.append("BB_UPPER_BREACH")
                score_points.append(0.25)
            elif current_price <= bb_lower:
                signals.append("BB_LOWER_BREACH")
                score_points.append(0.75)

        composite = float(np.mean(score_points)) if score_points else 0.5
        return signals, composite

    def _determine_trend(
        self,
        current_price: float,
        sma20: Optional[float],
        sma50: Optional[float],
        sma200: Optional[float],
    ) -> str:
        """Classify the current trend as bullish, bearish, or neutral."""
        bullish_count = 0
        bearish_count = 0

        for sma in [sma20, sma50, sma200]:
            if sma is None:
                continue
            if current_price > sma:
                bullish_count += 1
            else:
                bearish_count += 1

        if bullish_count > bearish_count:
            return "bullish"
        elif bearish_count > bullish_count:
            return "bearish"
        return "neutral"

    def _empty_output(self) -> Dict[str, Any]:
        return {
            "rsi": None,
            "macd": None,
            "macd_signal": None,
            "macd_histogram": None,
            "sma_20": None,
            "sma_50": None,
            "sma_200": None,
            "ema_20": None,
            "ema_50": None,
            "bb_upper": None,
            "bb_middle": None,
            "bb_lower": None,
            "bb_width": None,
            "atr": None,
            "obv": None,
            "technical_score": 0.5,
            "trend": "neutral",
            "signals": ["INSUFFICIENT_DATA"],
        }