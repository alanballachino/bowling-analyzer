"""API response models."""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from bowling_analyzer.models.analysis import AnalysisStatus


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    version: str
    timestamp: datetime


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str
    detail: Optional[str] = None
    status_code: int


class AnalysisStatusResponse(BaseModel):
    """Response for analysis status check."""

    analysis_id: str
    status: AnalysisStatus
    progress: Optional[float] = Field(
        default=None,
        description="Progress percentage (0-100)",
    )
    message: Optional[str] = None


class ScoresResponse(BaseModel):
    """Scores breakdown response."""

    overall: float
    approach: float
    timing: float
    release: float
    follow_through: float


class BallMetricsResponse(BaseModel):
    """Ball metrics response."""

    release_speed_mph: float
    average_speed_mph: float
    entry_angle_degrees: float
    ball_path_curvature: float


class PoseMetricsResponse(BaseModel):
    """Pose metrics response."""

    step_count: int
    step_timing_consistency: float
    average_knee_bend: float
    average_body_lean: float
    balance_score: float
    backswing_height: float


class AnalysisResponse(BaseModel):
    """Complete analysis response."""

    analysis_id: str
    status: AnalysisStatus
    created_at: datetime
    processing_time_seconds: float

    # Video metadata
    video_duration_seconds: float
    video_fps: float
    video_resolution: tuple[int, int]
    frames_processed: int

    # Scores
    scores: ScoresResponse

    # Metrics
    ball_metrics: Optional[BallMetricsResponse] = None
    pose_metrics: PoseMetricsResponse

    # Analysis
    strengths: list[str]
    areas_for_improvement: list[str]
    recommendations: list[str]

    # Output files
    annotated_video_url: Optional[str] = None

    # Raw data (if requested)
    raw_data: Optional[dict[str, Any]] = None

    class Config:
        """Pydantic config."""

        from_attributes = True


class AnalysisListResponse(BaseModel):
    """Response for listing analyses."""

    analyses: list[AnalysisStatusResponse]
    total: int
    page: int
    page_size: int
