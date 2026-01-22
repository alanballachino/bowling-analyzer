"""FastAPI application factory."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from bowling_analyzer import __version__
from bowling_analyzer.api.routes import analysis_router, health_router
from bowling_analyzer.config.settings import get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    settings = get_settings()

    # Create required directories
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.results_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Bowling Analyzer API v{__version__} starting...")
    logger.info(f"Upload directory: {settings.upload_dir}")
    logger.info(f"Results directory: {settings.results_dir}")

    yield

    logger.info("Bowling Analyzer API shutting down...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application.
    """
    settings = get_settings()

    app = FastAPI(
        title="Bowling Shot Analyzer API",
        description=(
            "Professional video analysis API for bowling shot analysis. "
            "Upload bowling videos to receive detailed analysis of form, "
            "timing, and ball metrics."
        ),
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(health_router)
    app.include_router(analysis_router)

    # Serve static files for results
    @app.get("/api/v1/results/{analysis_id}/video")
    async def serve_annotated_video(analysis_id: str):
        """Serve the annotated video file."""
        from bowling_analyzer.api.routes.analysis import _analyses

        if analysis_id not in _analyses:
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="Analysis not found")

        result = _analyses[analysis_id]
        if not result.annotated_video_path or not result.annotated_video_path.exists():
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="Annotated video not found")

        return FileResponse(
            result.annotated_video_path,
            media_type="video/mp4",
            filename=result.annotated_video_path.name,
        )

    return app


# Create default app instance
app = create_app()
