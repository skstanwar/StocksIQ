"""
Analysis routes — retrieve the latest cached analysis for a ticker.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, Request, status

from app.api.dependencies import get_prediction_service
from app.api.middleware.rate_limiter import limiter
from app.services.cache_service import cache_service
from app.services.prediction_service import PredictionService

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/analysis", tags=["Analysis"])


@router.get(
    "/{ticker}",
    summary="Get cached analysis for a ticker",
)
@limiter.limit("60/minute")
async def get_analysis(
    request: Request,
    ticker: str = Path(..., min_length=1, max_length=10),
    service: PredictionService = Depends(get_prediction_service),
) -> dict:
    """
    **GET /analysis/{ticker}**

    Returns the most recent cached analysis for the ticker without
    re-running the workflow. If no cached analysis exists, returns 404.
    """
    ticker = ticker.upper().strip()

    cache_key = cache_service.prediction_key(ticker)
    cached = await cache_service.get(cache_key)

    if not cached:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No cached analysis found for {ticker}. "
            f"Run GET /predict/{ticker} first.",
        )

    return cached