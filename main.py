"""
Stock Prediction AI — FastAPI application entrypoint.
Registers all routers, middleware, lifespan events, and observability.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from app.api.middleware.rate_limiter import limiter
from app.api.routes import analysis, health, history, prediction
from app.config.settings import get_settings
from app.database.connection import close_db, init_db
from app.services.cache_service import cache_service

# ── Settings & logging ────────────────────────────────────────────────────────
settings = get_settings()
settings.configure_langsmith()

structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer()
        if settings.DEBUG
        else structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(
        20 if not settings.DEBUG else 10  # INFO or DEBUG
    ),
)
logger = structlog.get_logger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "stock_api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "stock_api_request_duration_seconds",
    "API request latency",
    ["endpoint"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
)
PREDICTION_COUNT = Counter(
    "stock_predictions_total",
    "Total stock predictions",
    ["ticker", "direction"],
)


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown lifecycle for the FastAPI application."""
    logger.info(
        "app.startup",
        name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
    )

    # Initialize database
    await init_db()

    # Connect Redis
    await cache_service.connect()

    yield  # ── Application runs ───────────────────────────────────────────────

    # Cleanup
    await cache_service.disconnect()
    await close_db()
    logger.info("app.shutdown")


# ── FastAPI application ───────────────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Production-grade multi-agent stock prediction platform. "
        "Powered by LangGraph, OpenAI, Yahoo Finance, and NewsAPI.ai."
    ),
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    lifespan=lifespan,
)

# ── Rate limiter ──────────────────────────────────────────────────────────────
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.DEBUG else [],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Request logging & metrics middleware ──────────────────────────────────────
@app.middleware("http")
async def observability_middleware(request: Request, call_next) -> Response:
    """Log every request and record Prometheus metrics."""
    request_id = str(uuid.uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        request_id=request_id,
        method=request.method,
        path=request.url.path,
    )

    start = time.perf_counter()

    try:
        response: Response = await call_next(request)
    except Exception as exc:
        logger.error("request.unhandled_exception", error=str(exc))
        response = JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "Internal server error", "request_id": request_id},
        )

    latency = time.perf_counter() - start

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
    ).inc()
    REQUEST_LATENCY.labels(endpoint=request.url.path).observe(latency)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time"] = f"{latency * 1000:.2f}ms"

    logger.info(
        "request.completed",
        status=response.status_code,
        latency_ms=round(latency * 1000, 2),
    )

    return response


# ── Prometheus metrics endpoint ───────────────────────────────────────────────
@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    """Expose Prometheus metrics."""
    return Response(content=generate_latest(), media_type="text/plain")


# ── Register routers ──────────────────────────────────────────────────────────
app.include_router(health.router)
app.include_router(prediction.router)
app.include_router(analysis.router)
app.include_router(history.router)


# ── Root ──────────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "docs": "/docs" if settings.DEBUG else "disabled in production",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.DEBUG,
        workers=1 if settings.DEBUG else 4,
        log_level="debug" if settings.DEBUG else "info",
    )