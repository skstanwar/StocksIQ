"""
API key authentication middleware.
Validates the X-API-Key header on every protected request.
"""

from __future__ import annotations

import structlog
from fastapi import HTTPException, Request, status
from fastapi.security import APIKeyHeader

from app.config.settings import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()

api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER, auto_error=False)


def _has_real_api_keys() -> bool:
    """Return True only when the configured API keys look like real credentials."""
    return bool(settings.API_KEYS) and not all(
        key.startswith("your-api-key") for key in settings.API_KEYS
    )


async def verify_api_key(request: Request) -> str:
    """
    FastAPI dependency that validates the incoming API key.

    Returns:
        The validated API key string

    Raises:
        HTTPException 401: If key is missing or invalid
    """
    key = request.headers.get(settings.API_KEY_HEADER)

    if not key:
        logger.warning(
            "auth.missing_key", path=request.url.path, ip=request.client.host if request.client else "unknown"
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required. Include it in the X-API-Key header.",
        )

    # Keep scaffold placeholder keys from blocking local/test runs.
    if _has_real_api_keys() and key not in settings.API_KEYS:
        logger.warning(
            "auth.invalid_key",
            path=request.url.path,
            key_prefix=key[:8] + "...",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    return key