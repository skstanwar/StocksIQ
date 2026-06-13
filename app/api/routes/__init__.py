"""FastAPI route modules."""

from app.api.routes import health
from app.api.routes import prediction
from app.api.routes import analysis
from app.api.routes import history

__all__ = ["health", "prediction", "analysis", "history"]