"""Analysis routes for video processing."""

import asyncio
import logging
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Query, UploadFile

from bowling_analyzer.api.models.requests import AnalyzeRequest
from bowling_analyzer.api.models.responses import (
    AnalysisListResponse,
    AnalysisResponse,
    AnalysisStatusResponse,
    BallMetricsResponse,
    PoseMetricsResponse,
    ScoresResponse,
)
from bowling_analyzer.config.settings import get_settings
from bowling_analyzer.core.analyzer import BowlingAnalyzer
from bowling_analyzer.models.analysis import AnalysisResult, AnalysisStatus

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Analysis"])

# In-memory storage for analysis results (use database in production)
_analyses: dict[str, AnalysisResult] = {}
_analysis_progress: dict[str, float] = {}


def _update_progress(analysis_id: str):
    """Create a progress callback for an analysis."""

    def callback(current: int, total: int) -> None:
        _analysis_progress[analysis_id] = (current / total) * 100 if total > 0 else 0

    return callback


async def _run_analysis(
    analysis_id: str,
    video_path: Path,
    save_annotated: bool,
) -> None:
    """Run video analysis in background."""
    settings = get_settings()

    try:
        analyzer = BowlingAnalyzer(settings=settings)

        # Run in thread pool since analysis is CPU-bound
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: analyzer.analyze_video(
                video_path,
                save_annotated=save_annotated,
                output_dir=settings.results_dir,
                progress_callback=_update_progress(analysis_id),
            ),
        )

        result.analysis_id = analysis_id
        _analyses[analysis_id] = result

    except Exception as e:
        logger.error(f"Analysis {analysis_id} failed: {e}")
        _analyses[analysis_id] = AnalysisResult(
            analysis_id=analysis_id,
            video_path=video_path,
            status=AnalysisStatus.FAILED,
            error_message=str(e),
        )

    finally:
        _analysis_progress.pop(analysis_id, None)


def _result_to_response(result: AnalysisResult) -> AnalysisResponse:
    """Convert AnalysisResult to API response."""
    settings = get_settings()

    ball_metrics = None
    if result.ball_metrics.average_speed_mph > 0:
        ball_metrics = BallMetricsResponse(
            release_speed_mph=result.ball_metrics.release_speed_mph,
            average_speed_mph=result.ball_metrics.average_speed_mph,
            entry_angle_degrees=result.ball_metrics.entry_angle_degrees,
            ball_path_curvature=result.ball_metrics.ball_path_curvature,
        )

    annotated_url = None
    if result.annotated_video_path and result.annotated_video_path.exists():
        annotated_url = f"/api/v1/results/{result.analysis_id}/video"

    return AnalysisResponse(
        analysis_id=result.analysis_id,
        status=result.status,
        created_at=result.created_at,
        processing_time_seconds=result.processing_time_seconds,
        video_duration_seconds=result.video_duration_seconds,
        video_fps=result.video_fps,
        video_resolution=result.video_resolution,
        frames_processed=result.frames_processed,
        scores=ScoresResponse(
            overall=result.form_analysis.overall_score,
            approach=result.form_analysis.approach_score,
            timing=result.form_analysis.timing_score,
            release=result.form_analysis.release_score,
            follow_through=result.form_analysis.follow_through_score,
        ),
        ball_metrics=ball_metrics,
        pose_metrics=PoseMetricsResponse(
            step_count=result.pose_metrics.step_count,
            step_timing_consistency=result.pose_metrics.step_timing_consistency,
            average_knee_bend=result.pose_metrics.average_knee_bend,
            average_body_lean=result.pose_metrics.average_body_lean,
            balance_score=result.pose_metrics.balance_score,
            backswing_height=result.pose_metrics.backswing_height,
        ),
        strengths=result.form_analysis.strengths,
        areas_for_improvement=result.form_analysis.areas_for_improvement,
        recommendations=result.form_analysis.recommendations,
        annotated_video_url=annotated_url,
    )


@router.post("/analyze", response_model=AnalysisStatusResponse)
async def analyze_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Video file to analyze"),
    save_annotated: bool = Query(default=True, description="Save annotated video"),
) -> AnalysisStatusResponse:
    """Upload and analyze a bowling video.

    The analysis runs in the background. Use the returned analysis_id
    to check status and retrieve results.
    """
    settings = get_settings()

    # Validate file
    if not video.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    extension = video.filename.split(".")[-1].lower()
    if extension not in settings.supported_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {extension}. "
            f"Supported: {settings.supported_formats}",
        )

    # Generate analysis ID
    analysis_id = str(uuid.uuid4())

    # Create upload directory
    upload_dir = settings.upload_dir / analysis_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded file
    video_path = upload_dir / video.filename
    try:
        async with aiofiles.open(video_path, "wb") as f:
            content = await video.read()

            # Check file size
            size_mb = len(content) / (1024 * 1024)
            if size_mb > settings.max_video_size_mb:
                raise HTTPException(
                    status_code=400,
                    detail=f"File too large: {size_mb:.1f}MB. "
                    f"Maximum: {settings.max_video_size_mb}MB",
                )

            await f.write(content)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    # Initialize analysis status
    _analyses[analysis_id] = AnalysisResult(
        analysis_id=analysis_id,
        video_path=video_path,
        status=AnalysisStatus.PENDING,
        created_at=datetime.now(),
    )
    _analysis_progress[analysis_id] = 0.0

    # Start background analysis
    background_tasks.add_task(_run_analysis, analysis_id, video_path, save_annotated)

    return AnalysisStatusResponse(
        analysis_id=analysis_id,
        status=AnalysisStatus.PENDING,
        progress=0.0,
        message="Analysis started. Check status at /api/v1/status/{analysis_id}",
    )


@router.get("/status/{analysis_id}", response_model=AnalysisStatusResponse)
async def get_analysis_status(analysis_id: str) -> AnalysisStatusResponse:
    """Get the status of an analysis."""
    if analysis_id not in _analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")

    result = _analyses[analysis_id]
    progress = _analysis_progress.get(analysis_id)

    message = None
    if result.status == AnalysisStatus.COMPLETED:
        message = "Analysis completed successfully"
    elif result.status == AnalysisStatus.FAILED:
        message = f"Analysis failed: {result.error_message}"
    elif result.status == AnalysisStatus.PROCESSING:
        message = "Analysis in progress"

    return AnalysisStatusResponse(
        analysis_id=analysis_id,
        status=result.status,
        progress=progress,
        message=message,
    )


@router.get("/results/{analysis_id}", response_model=AnalysisResponse)
async def get_analysis_results(analysis_id: str) -> AnalysisResponse:
    """Get the results of a completed analysis."""
    if analysis_id not in _analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")

    result = _analyses[analysis_id]

    if result.status == AnalysisStatus.PENDING:
        raise HTTPException(status_code=202, detail="Analysis not yet started")

    if result.status == AnalysisStatus.PROCESSING:
        raise HTTPException(status_code=202, detail="Analysis still in progress")

    if result.status == AnalysisStatus.FAILED:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {result.error_message}")

    return _result_to_response(result)


@router.get("/results/{analysis_id}/summary")
async def get_analysis_summary(analysis_id: str) -> dict:
    """Get a text summary of the analysis."""
    if analysis_id not in _analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")

    result = _analyses[analysis_id]

    if result.status != AnalysisStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="Analysis not completed")

    analyzer = BowlingAnalyzer()
    summary = analyzer.get_analysis_summary(result)

    return {"analysis_id": analysis_id, "summary": summary}


@router.delete("/results/{analysis_id}")
async def delete_analysis(analysis_id: str) -> dict:
    """Delete an analysis and its associated files."""
    if analysis_id not in _analyses:
        raise HTTPException(status_code=404, detail="Analysis not found")

    result = _analyses.pop(analysis_id)
    _analysis_progress.pop(analysis_id, None)

    # Clean up files
    settings = get_settings()
    upload_dir = settings.upload_dir / analysis_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir)

    return {"message": f"Analysis {analysis_id} deleted"}


@router.get("/analyses", response_model=AnalysisListResponse)
async def list_analyses(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    status: Optional[AnalysisStatus] = Query(default=None),
) -> AnalysisListResponse:
    """List all analyses with optional filtering."""
    analyses = list(_analyses.values())

    # Filter by status
    if status:
        analyses = [a for a in analyses if a.status == status]

    # Sort by creation time (newest first)
    analyses.sort(key=lambda a: a.created_at, reverse=True)

    # Paginate
    total = len(analyses)
    start = (page - 1) * page_size
    end = start + page_size
    paginated = analyses[start:end]

    return AnalysisListResponse(
        analyses=[
            AnalysisStatusResponse(
                analysis_id=a.analysis_id,
                status=a.status,
                progress=_analysis_progress.get(a.analysis_id),
            )
            for a in paginated
        ],
        total=total,
        page=page,
        page_size=page_size,
    )
