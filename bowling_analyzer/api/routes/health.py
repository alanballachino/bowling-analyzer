"""Health check routes."""

from datetime import datetime

from fastapi import APIRouter

from bowling_analyzer import __version__
from bowling_analyzer.api.models.responses import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check API health status."""
    return HealthResponse(
        status="healthy",
        version=__version__,
        timestamp=datetime.now(),
    )


@router.get("/")
async def root() -> dict:
    """Root endpoint with API info."""
    return {
        "name": "Bowling Shot Analyzer API",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
    }
