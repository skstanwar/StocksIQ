"""
FastAPI shared dependencies for dependency injection.
"""

from __future__ import annotations

from typing import AsyncGenerator

import structlog
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.middleware import auth
from app.database.connection import get_db_session
from app.services.cache_service import cache_service

logger = structlog.get_logger(__name__)


async def get_api_key(request: Request) -> str:
    """Resolve API key verification at request time so tests can patch it."""
    return await auth.verify_api_key(request)


async def get_prediction_service(
    db: AsyncSession = Depends(get_db_session),
    _api_key: str = Depends(get_api_key),
) -> object:
    """Inject PredictionService with a DB session and authenticated API key."""
    from app.api.routes import prediction as prediction_routes

    return prediction_routes.PredictionService(db_session=db)


async def get_cache() -> None:
    """Verify Redis is available. Used in health checks."""
    healthy = await cache_service.health_check()
    if not healthy:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Cache service unavailable.",
        )