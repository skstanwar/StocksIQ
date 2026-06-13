"""
Health check endpoints.
"""

from __future__ import annotations

from datetime import datetime

import structlog
from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.config.settings import get_settings
from app.database.connection import engine
from app.models.response_models import HealthResponse
from app.services.cache_service import cache_service

logger = structlog.get_logger(__name__)
settings = get_settings()

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Application health check",
)
async def health_check() -> HealthResponse:
    """
    Returns the health status of all critical services:
    - Application
    - PostgreSQL database
    - Redis cache
    """
    services: dict[str, str] = {}

    # ── Check PostgreSQL ────────────────────────────────────────────────────
    try:
        async with engine.connect() as conn:
            await conn.execute(__import__("sqlalchemy").text("SELECT 1"))
        services["postgresql"] = "healthy"
    except Exception as exc:
        services["postgresql"] = f"unhealthy: {str(exc)[:50]}"

    # ── Check Redis ─────────────────────────────────────────────────────────
    try:
        redis_ok = await cache_service.health_check()
        services["redis"] = "healthy" if redis_ok else "unhealthy"
    except Exception:
        services["redis"] = "unhealthy"

    overall_status = (
        "healthy"
        if all(v == "healthy" for v in services.values())
        else "degraded"
    )

    return HealthResponse(
        status=overall_status,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        timestamp=datetime.utcnow(),
        services=services,
    )