"""
Rate limiting middleware using slowapi (Starlette/FastAPI compatible).
"""

from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address

# Global limiter instance — keyed by client IP address
limiter = Limiter(key_func=get_remote_address)