"""
Prediction repository — all DB operations for predictions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import structlog
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database.models import AgentOutput, Prediction

logger = structlog.get_logger(__name__)


class PredictionRepository:
    """Data access layer for prediction persistence."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        ticker: str,
        request_id: str,
        direction: str,
        confidence_score: float,
        risk_level: str,
        current_price: Optional[float],
        one_day_target: Optional[float],
        one_week_target: Optional[float],
        one_month_target: Optional[float],
        full_prediction: Dict[str, Any],
        investment_thesis: Optional[str],
        processing_time_ms: Optional[float] = None,
        user_id: Optional[str] = None,
    ) -> Prediction:
        """Persist a new prediction to the database."""
        prediction = Prediction(
            ticker=ticker,
            request_id=request_id,
            user_id=user_id,
            direction=direction,
            confidence_score=confidence_score,
            risk_level=risk_level,
            current_price=current_price,
            one_day_target=one_day_target,
            one_week_target=one_week_target,
            one_month_target=one_month_target,
            full_prediction=full_prediction,
            investment_thesis=investment_thesis,
            processing_time_ms=processing_time_ms,
        )
        self._session.add(prediction)
        await self._session.flush()
        logger.info("prediction.created", request_id=request_id, ticker=ticker)
        return prediction

    async def get_by_request_id(self, request_id: str) -> Optional[Prediction]:
        """Fetch a prediction by its request ID."""
        stmt = (
            select(Prediction)
            .options(selectinload(Prediction.agent_outputs))
            .where(Prediction.request_id == request_id)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_history(
        self, ticker: str, limit: int = 20, offset: int = 0
    ) -> List[Prediction]:
        """Return paginated prediction history for a ticker."""
        stmt = (
            select(Prediction)
            .where(Prediction.ticker == ticker)
            .order_by(desc(Prediction.created_at))
            .limit(limit)
            .offset(offset)
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def add_agent_output(
        self,
        prediction_id: str,
        agent_name: str,
        output_data: Dict[str, Any],
        execution_time_ms: Optional[float] = None,
        success: bool = True,
        error_message: Optional[str] = None,
    ) -> AgentOutput:
        """Persist a single agent's output linked to a prediction."""
        agent_output = AgentOutput(
            prediction_id=prediction_id,
            agent_name=agent_name,
            output_data=output_data,
            execution_time_ms=execution_time_ms,
            success=success,
            error_message=error_message,
        )
        self._session.add(agent_output)
        await self._session.flush()
        return agent_output