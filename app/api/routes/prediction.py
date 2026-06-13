"""
Prediction API routes — primary endpoints for stock analysis.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict

import structlog
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from pydantic import ValidationError

from app.api.dependencies import get_prediction_service
from app.api.middleware.rate_limiter import limiter
from app.models.request_models import PredictRequest
from app.models.response_models import ErrorResponse, PredictionResponse
from app.services.prediction_service import PredictionService

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.get(
    "/{ticker}",
    summary="Predict stock direction for a given ticker",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid ticker"},
        401: {"model": ErrorResponse, "description": "Unauthorized"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        500: {"model": ErrorResponse, "description": "Internal error"},
    },
)
@limiter.limit("20/minute")
async def predict_get(
    request: Request,
    ticker: str = Path(
        ...,
        description="Stock ticker symbol (e.g., AAPL)",
        min_length=1,
        max_length=10,
    ),
    force_refresh: bool = Query(
        default=False,
        description="Bypass cache and force fresh analysis",
    ),
    service: PredictionService = Depends(get_prediction_service),
) -> Dict[str, Any]:
    """
    **GET /predict/{ticker}**

    Run a complete multi-agent stock prediction analysis.

    - Validates the ticker symbol
    - Fetches live market data, news, technicals, and fundamentals
    - Runs the LangGraph multi-agent pipeline
    - Returns a structured prediction with confidence score and investment thesis
    """
    request_id = str(uuid.uuid4())
    ticker = ticker.upper().strip()

    logger.info(
        "api.predict.started",
        ticker=ticker,
        request_id=request_id,
        force_refresh=force_refresh,
    )

    try:
        result = await service.predict(
            ticker=ticker,
            request_id=request_id,
            force_refresh=force_refresh,
        )
        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(
            "api.predict.failed",
            ticker=ticker,
            request_id=request_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed. Request ID: {request_id}",
        )


@router.post(
    "",
    summary="Predict stock direction (POST with request body)",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)
@limiter.limit("20/minute")
async def predict_post(
    request: Request,
    body: Dict[str, Any],
    service: PredictionService = Depends(get_prediction_service),
) -> Dict[str, Any]:
    """
    **POST /predict**

    Same as GET /predict/{ticker} but accepts a JSON body with
    additional configuration options.
    """
    request_id = str(uuid.uuid4())

    try:
        request_body = PredictRequest.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        )

    logger.info(
        "api.predict_post.started",
        ticker=request_body.ticker,
        request_id=request_id,
    )

    try:
        result = await service.predict(
            ticker=request_body.ticker,
            request_id=request_id,
            user_id=request_body.user_id,
            force_refresh=request_body.force_refresh,
        )
        return result

    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error("api.predict_post.failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed. Request ID: {request_id}",
        )