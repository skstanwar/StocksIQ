"""
History routes — retrieve past predictions for a ticker.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, Path, Query, Request, status

from app.api.dependencies import get_prediction_service
from app.api.middleware.rate_limiter import limiter
from app.models.response_models import HistoryResponse
from app.services.prediction_service import PredictionService

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/history", tags=["History"])


@router.get(
    "/{ticker}",
    response_model=HistoryResponse,
    summary="Retrieve prediction history for a ticker",
)
@limiter.limit("30/minute")
async def get_history(
    request: Request,
    ticker: str = Path(..., min_length=1, max_length=10),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: PredictionService = Depends(get_prediction_service),
) -> HistoryResponse:
    """
    **GET /history/{ticker}**

    Returns paginated historical predictions for the specified ticker,
    ordered by most recent first.
    """
    ticker = ticker.upper().strip()
    result = await service.get_history(ticker, limit=limit, offset=offset)
    return HistoryResponse(**result)