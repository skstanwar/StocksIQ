"""LLM prompt templates for all agents."""

from app.prompts.prediction_prompts import (
    prediction_prompt,
    sentiment_prompt,
    fundamental_prompt,
    thesis_prompt,
    news_prompt,
    risk_prompt,
)

__all__ = [
    "prediction_prompt",
    "sentiment_prompt",
    "fundamental_prompt",
    "thesis_prompt",
    "news_prompt",
    "risk_prompt",
]