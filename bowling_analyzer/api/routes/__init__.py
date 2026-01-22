"""API route modules."""

from bowling_analyzer.api.routes.analysis import router as analysis_router
from bowling_analyzer.api.routes.health import router as health_router

__all__ = ["analysis_router", "health_router"]
