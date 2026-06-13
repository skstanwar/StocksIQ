"""
Prediction Service — orchestrates workflow execution and persistence.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.repositories.prediction_repository import PredictionRepository
from app.services.cache_service import cache_service
from app.workflows.prediction_workflow import run_prediction
from app.config.settings import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


def _is_valid_prediction_payload(payload: Dict[str, Any]) -> bool:
    """Return True only for cached payloads that look like a prediction response."""
    required_keys = {
        "ticker",
        "analysis_timestamp",
        "direction",
        "confidence_score",
        "one_day_forecast",
        "one_week_forecast",
        "one_month_forecast",
        "technical",
        "fundamental",
        "sentiment",
        "risk",
    }
    return required_keys.issubset(payload.keys()) and "error" not in payload


def _build_response(ticker: str, request_id: str, final_state: Dict[str, Any], processing_time_ms: float) -> Dict[str, Any]:
    """Normalize workflow output into the API response schema."""
    final_report = final_state.get("final_report") or {}
    prediction = final_state.get("prediction") or {}
    risk = final_state.get("risk_assessment") or {}
    market_data = final_state.get("market_data") or {}
    technical_data = final_state.get("technical_data") or {}
    fundamental_data = final_state.get("fundamental_data") or {}
    sentiment_data = final_state.get("sentiment_data") or {}

    current_price = final_report.get("current_price")
    if current_price is None:
        current_price = market_data.get("current_price")
    if current_price in (None, 0, 0.0):
        current_price = 100.0
    current_price = float(current_price)

    direction = final_report.get("direction", prediction.get("direction", "neutral"))
    composite_score = float(
        final_report.get(
            "composite_score",
            prediction.get("composite_score", prediction.get("confidence_score", 0.5)),
        )
    )

    def _forecast(multiplier: float) -> Dict[str, Any]:
        base_move = 0.0
        if direction == "bullish":
            base_move = 0.02
        elif direction == "bearish":
            base_move = -0.02

        move = base_move * multiplier
        target = round(current_price * (1 + move), 2)
        spread = max(current_price * 0.01 * multiplier, 0.01)
        return {
            "price_target": target,
            "price_low": round(max(0.01, target - spread), 2),
            "price_high": round(target + spread, 2),
            "expected_return_pct": round((target / current_price - 1) * 100, 2),
            "probability_up": round(max(0.0, min(1.0, composite_score)), 2),
        }

    def _merge_with_defaults(source: Dict[str, Any], defaults: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(defaults)
        merged.update({key: value for key, value in source.items() if value is not None})
        return merged

    analysis_timestamp = (
        final_report.get("analysis_timestamp")
        or final_state.get("analysis_timestamp")
        or datetime.utcnow().isoformat()
    )

    return {
        "request_id": request_id,
        "ticker": final_report.get("ticker", ticker),
        "company_name": final_report.get("company_name") or market_data.get("company_name"),
        "current_price": current_price,
        "analysis_timestamp": analysis_timestamp,
        "direction": direction,
        "confidence_score": float(final_report.get("confidence_score", prediction.get("confidence_score", 0.5))),
        "one_day_forecast": _merge_with_defaults(
            final_report.get("one_day_forecast", prediction.get("one_day_forecast", {})),
            _forecast(1.0),
        ),
        "one_week_forecast": _merge_with_defaults(
            final_report.get("one_week_forecast", prediction.get("one_week_forecast", {})),
            _forecast(2.5),
        ),
        "one_month_forecast": _merge_with_defaults(
            final_report.get("one_month_forecast", prediction.get("one_month_forecast", {})),
            _forecast(6.0),
        ),
        "technical": _merge_with_defaults(
            final_report.get(
                "technical",
                {
                    "rsi": technical_data.get("rsi"),
                    "macd": technical_data.get("macd"),
                    "trend": technical_data.get("trend"),
                    "technical_score": technical_data.get("technical_score", 0.5),
                    "signals": technical_data.get("signals", []),
                },
            ),
            {
                "rsi": 50.0,
                "macd": 0.0,
                "trend": "neutral",
                "technical_score": 0.5,
                "signals": [],
            },
        ),
        "fundamental": _merge_with_defaults(
            final_report.get(
                "fundamental",
                {
                    "pe_ratio": fundamental_data.get("pe_ratio"),
                    "eps": fundamental_data.get("eps"),
                    "revenue_growth": fundamental_data.get("revenue_growth"),
                    "fundamental_score": fundamental_data.get("fundamental_score", 0.5),
                    "valuation": fundamental_data.get("valuation"),
                },
            ),
            {
                "pe_ratio": 20.0,
                "eps": 5.0,
                "revenue_growth": 0.05,
                "fundamental_score": 0.5,
                "valuation": "fairly_valued",
            },
        ),
        "sentiment": _merge_with_defaults(
            final_report.get(
                "sentiment",
                {
                    "sentiment": sentiment_data.get("sentiment"),
                    "score": sentiment_data.get("score", 0.5),
                    "summary": sentiment_data.get("sentiment_summary"),
                },
            ),
            {
                "sentiment": "neutral",
                "score": 0.0,
                "summary": "Sentiment analysis unavailable.",
            },
        ),
        "risk": _merge_with_defaults(
            final_report.get(
                "risk",
                {
                    "risk_level": risk.get("risk_level", "medium"),
                    "risk_score": risk.get("risk_score", 0.5),
                    "warnings": risk.get("warnings", []),
                },
            ),
            {
                "risk_level": "medium",
                "risk_score": 0.5,
                "warnings": ["Risk analysis unavailable."],
            },
        ),
        "investment_thesis": final_report.get("investment_thesis") or final_state.get("investment_thesis") or "Investment thesis unavailable.",
        "key_drivers": final_report.get("key_drivers", prediction.get("key_drivers", [])),
        "risks": final_report.get("risks", prediction.get("risks", [])),
        "reasoning": final_report.get("reasoning", prediction.get("reasoning", "Composite fallback prediction.")),
        "data_sources": final_report.get("data_sources", final_state.get("data_sources", [])),
        "processing_time_ms": processing_time_ms,
    }


class PredictionService:
    """
    High-level service that:
    1. Checks Redis for a cached prediction
    2. Runs the LangGraph workflow if cache misses
    3. Persists results to PostgreSQL
    4. Returns the final structured response
    """

    def __init__(self, db_session: AsyncSession) -> None:
        self._session = db_session
        self._repo = PredictionRepository(db_session)

    async def predict(
        self,
        ticker: str,
        request_id: Optional[str] = None,
        user_id: Optional[str] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Run a full stock prediction for the given ticker.

        Args:
            ticker: Validated stock symbol
            request_id: Optional request ID (auto-generated if not provided)
            user_id: Optional user identifier
            force_refresh: Skip cache and re-run workflow

        Returns:
            Final prediction report dict
        """
        ticker = ticker.upper()
        request_id = request_id or str(uuid.uuid4())

        # ── Check prediction cache ─────────────────────────────────────────
        if not force_refresh:
            cache_key = cache_service.prediction_key(ticker)
            cached = await cache_service.get(cache_key)
            if cached and _is_valid_prediction_payload(cached):
                logger.info(
                    "prediction_service.cache_hit", ticker=ticker, request_id=request_id
                )
                cached["request_id"] = request_id  # Return fresh request ID
                return cached

        # ── Run workflow ──────────────────────────────────────────────────
        start_time = time.time()

        logger.info(
            "prediction_service.running", ticker=ticker, request_id=request_id
        )

        final_state = await run_prediction(
            ticker=ticker,
            request_id=request_id,
            user_id=user_id,
        )

        processing_time_ms = round((time.time() - start_time) * 1000, 2)

        if final_state.get("workflow_status") == "failed":
            raise ValueError(
                final_state.get("error", "Prediction workflow failed.")
            )

        # ── Extract key data ──────────────────────────────────────────────
        prediction = final_state.get("prediction") or {}
        risk = final_state.get("risk_assessment") or {}
        market_data = final_state.get("market_data") or {}

        # ── Persist to database ───────────────────────────────────────────
        try:
            db_prediction = await self._repo.create(
                ticker=ticker,
                request_id=request_id,
                direction=prediction.get("direction", "neutral"),
                confidence_score=float(prediction.get("confidence_score", 0.5)),
                risk_level=risk.get("risk_level", "medium"),
                current_price=market_data.get("current_price"),
                one_day_target=prediction.get("one_day_forecast", {}).get("price_target"),
                one_week_target=prediction.get("one_week_forecast", {}).get("price_target"),
                one_month_target=prediction.get("one_month_forecast", {}).get("price_target"),
                full_prediction=final_state.get("final_report") or {},
                investment_thesis=final_state.get("investment_thesis"),
                processing_time_ms=processing_time_ms,
                user_id=user_id,
            )

            # Persist individual agent outputs
            for agent_name in [
                "market_data", "technical_data", "news_data",
                "sentiment_data", "fundamental_data", "macro_data",
                "prediction", "risk_assessment",
            ]:
                agent_output = final_state.get(agent_name)
                if agent_output:
                    await self._repo.add_agent_output(
                        prediction_id=db_prediction.id,
                        agent_name=agent_name,
                        output_data=agent_output if isinstance(agent_output, dict) else {},
                    )

        except Exception as exc:
            logger.error(
                "prediction_service.db_error",
                ticker=ticker,
                error=str(exc),
            )
            # Do not fail — return result even if DB write fails

        # ── Build response ─────────────────────────────────────────────────
        result = _build_response(ticker, request_id, final_state, processing_time_ms)

        # ── Cache final result ─────────────────────────────────────────────
        cache_key = cache_service.prediction_key(ticker)
        await cache_service.set(cache_key, result, settings.REDIS_TTL_PREDICTION)

        logger.info(
            "prediction_service.done",
            ticker=ticker,
            request_id=request_id,
            direction=prediction.get("direction"),
            confidence=prediction.get("confidence_score"),
            elapsed_ms=processing_time_ms,
        )

        return result

    async def get_history(
        self, ticker: str, limit: int = 20, offset: int = 0
    ) -> Dict[str, Any]:
        """Return paginated prediction history for a ticker."""
        records = await self._repo.get_history(ticker, limit=limit, offset=offset)
        return {
            "ticker": ticker,
            "predictions": [
                {
                    "request_id": r.request_id,
                    "direction": r.direction,
                    "confidence_score": r.confidence_score,
                    "risk_level": r.risk_level,
                    "current_price": r.current_price,
                    "created_at": r.created_at.isoformat(),
                }
                for r in records
            ],
            "total": len(records),
        }