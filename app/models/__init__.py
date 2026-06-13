"""
Pydantic and TypedDict models.

Intentionally empty — import directly from submodules to prevent
Pydantic v2 from resolving annotations in the wrong namespace.

Usage:
    from app.models.state_models   import StockAnalysisState
    from app.models.request_models import PredictRequest, AnalysisRequest
    from app.models.response_models import (
        PredictionResponse, HealthResponse,
        ErrorResponse, HistoryResponse,
    )
"""