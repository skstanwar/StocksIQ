"""
FastAPI request models with strict validation.
No 'from __future__ import annotations' — Pydantic v2 resolves
annotations at class-definition time and needs real type objects,
not deferred strings.
"""

import re
from typing import Optional

from pydantic import BaseModel, Field, field_validator


VALID_TICKER_PATTERN = re.compile(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")


class PredictRequest(BaseModel):
    """Request body for POST /predict endpoint."""

    ticker: str = Field(
        ...,
        description="Stock ticker symbol (e.g., AAPL, TSLA, MSFT)",
        min_length=1,
        max_length=10,
    )
    include_technicals: bool = Field(
        default=True,
        description="Include technical analysis in the report",
    )
    include_fundamentals: bool = Field(
        default=True,
        description="Include fundamental analysis in the report",
    )
    include_news: bool = Field(
        default=True,
        description="Include news analysis in the report",
    )
    include_macro: bool = Field(
        default=True,
        description="Include macroeconomic analysis in the report",
    )
    force_refresh: bool = Field(
        default=False,
        description="Bypass cache and force fresh data fetch",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="Optional user identifier for audit logging",
    )

    @field_validator("ticker")
    @classmethod
    def sanitize_ticker(cls, v: str) -> str:
        """Uppercase and validate ticker format."""
        v = v.upper().strip()
        if not VALID_TICKER_PATTERN.match(v):
            raise ValueError(
                f"Invalid ticker format: '{v}'. "
                "Must be 1-5 uppercase letters, optionally followed by . and 1-2 letters."
            )
        return v


class AnalysisRequest(BaseModel):
    """Request body for POST /analysis endpoint."""

    ticker: str = Field(..., min_length=1, max_length=10)
    analysis_type: str = Field(
        default="full",
        description="Type: 'full' | 'technical' | 'fundamental' | 'news'",
    )

    @field_validator("ticker")
    @classmethod
    def sanitize_ticker(cls, v: str) -> str:
        v = v.upper().strip()
        if not VALID_TICKER_PATTERN.match(v):
            raise ValueError(f"Invalid ticker: {v}")
        return v

    @field_validator("analysis_type")
    @classmethod
    def validate_analysis_type(cls, v: str) -> str:
        allowed = {"full", "technical", "fundamental", "news"}
        if v not in allowed:
            raise ValueError(f"analysis_type must be one of: {allowed}")
        return v