"""Analysis result data models."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel


class AnalysisStatus(str, Enum):
    """Status of video analysis."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class BowlingPhase(str, Enum):
    """Phases of a bowling delivery."""

    STANCE = "stance"
    PUSHAWAY = "pushaway"
    DOWNSWING = "downswing"
    BACKSWING = "backswing"
    FORWARD_SWING = "forward_swing"
    RELEASE = "release"
    FOLLOW_THROUGH = "follow_through"


@dataclass
class PoseMetrics:
    """Metrics derived from pose estimation."""

    # Timing metrics (in frames)
    approach_start_frame: Optional[int] = None
    release_frame: Optional[int] = None
    follow_through_end_frame: Optional[int] = None

    # Approach metrics
    step_count: int = 0
    step_timing_consistency: float = 0.0  # 0-1 score
    approach_tempo_ms: float = 0.0  # Average time between steps

    # Body position metrics
    average_knee_bend: float = 0.0  # Degrees at release
    average_body_lean: float = 0.0  # Degrees forward lean
    shoulder_alignment_score: float = 0.0  # 0-1 score

    # Arm swing metrics
    backswing_height: float = 0.0  # Normalized 0-1
    arm_swing_plane_consistency: float = 0.0  # 0-1 score
    elbow_angle_at_release: float = 0.0  # Degrees

    # Balance metrics
    balance_score: float = 0.0  # 0-1 overall balance score
    finish_position_hold_frames: int = 0

    # Phase detection
    detected_phases: list[tuple[BowlingPhase, int, int]] = field(default_factory=list)


@dataclass
class BallMetrics:
    """Metrics derived from ball tracking."""

    # Speed metrics
    release_speed_mph: float = 0.0
    average_speed_mph: float = 0.0
    max_speed_mph: float = 0.0
    speed_at_pins_mph: float = 0.0

    # Trajectory metrics
    trajectory_points: list[tuple[float, float]] = field(default_factory=list)
    entry_angle_degrees: float = 0.0  # Angle at pin deck
    ball_path_curvature: float = 0.0  # Measure of hook

    # Position metrics
    release_position: Optional[tuple[float, float]] = None
    breakpoint_position: Optional[tuple[float, float]] = None

    # Rev rate estimation (if detectable)
    estimated_rev_rate: Optional[float] = None  # RPM


@dataclass
class ReleaseMetrics:
    """Metrics specific to the release point."""

    release_frame: Optional[int] = None
    release_timestamp_ms: float = 0.0

    # Hand position
    wrist_position: Optional[tuple[float, float]] = None
    release_angle: float = 0.0  # Angle of arm at release

    # Timing
    time_from_approach_start_ms: float = 0.0

    # Coordination
    slide_foot_position: Optional[tuple[float, float]] = None
    body_position_score: float = 0.0  # 0-1 score for proper positioning


@dataclass
class FormAnalysis:
    """Overall form analysis and recommendations."""

    # Scores (0-100)
    overall_score: float = 0.0
    approach_score: float = 0.0
    timing_score: float = 0.0
    release_score: float = 0.0
    follow_through_score: float = 0.0

    # Strengths and areas for improvement
    strengths: list[str] = field(default_factory=list)
    areas_for_improvement: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    # Comparison data (if reference available)
    comparison_notes: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """Complete analysis result for a bowling video."""

    # Identification
    analysis_id: str = ""
    video_path: Optional[Path] = None
    created_at: datetime = field(default_factory=datetime.now)

    # Status
    status: AnalysisStatus = AnalysisStatus.PENDING
    error_message: Optional[str] = None
    processing_time_seconds: float = 0.0

    # Video metadata
    video_duration_seconds: float = 0.0
    video_fps: float = 0.0
    video_resolution: tuple[int, int] = (0, 0)
    total_frames: int = 0
    frames_processed: int = 0

    # Analysis results
    pose_metrics: PoseMetrics = field(default_factory=PoseMetrics)
    ball_metrics: BallMetrics = field(default_factory=BallMetrics)
    release_metrics: ReleaseMetrics = field(default_factory=ReleaseMetrics)
    form_analysis: FormAnalysis = field(default_factory=FormAnalysis)

    # Raw data references
    annotated_video_path: Optional[Path] = None
    frame_data_path: Optional[Path] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "analysis_id": self.analysis_id,
            "video_path": str(self.video_path) if self.video_path else None,
            "created_at": self.created_at.isoformat(),
            "status": self.status.value,
            "error_message": self.error_message,
            "processing_time_seconds": self.processing_time_seconds,
            "video_metadata": {
                "duration_seconds": self.video_duration_seconds,
                "fps": self.video_fps,
                "resolution": self.video_resolution,
                "total_frames": self.total_frames,
                "frames_processed": self.frames_processed,
            },
            "pose_metrics": {
                "approach_start_frame": self.pose_metrics.approach_start_frame,
                "release_frame": self.pose_metrics.release_frame,
                "step_count": self.pose_metrics.step_count,
                "average_knee_bend": self.pose_metrics.average_knee_bend,
                "average_body_lean": self.pose_metrics.average_body_lean,
                "balance_score": self.pose_metrics.balance_score,
            },
            "ball_metrics": {
                "release_speed_mph": self.ball_metrics.release_speed_mph,
                "average_speed_mph": self.ball_metrics.average_speed_mph,
                "entry_angle_degrees": self.ball_metrics.entry_angle_degrees,
                "trajectory_points": self.ball_metrics.trajectory_points,
            },
            "release_metrics": {
                "release_frame": self.release_metrics.release_frame,
                "release_angle": self.release_metrics.release_angle,
            },
            "form_analysis": {
                "overall_score": self.form_analysis.overall_score,
                "approach_score": self.form_analysis.approach_score,
                "timing_score": self.form_analysis.timing_score,
                "release_score": self.form_analysis.release_score,
                "follow_through_score": self.form_analysis.follow_through_score,
                "strengths": self.form_analysis.strengths,
                "areas_for_improvement": self.form_analysis.areas_for_improvement,
                "recommendations": self.form_analysis.recommendations,
            },
            "annotated_video_path": (
                str(self.annotated_video_path) if self.annotated_video_path else None
            ),
        }


class AnalysisRequest(BaseModel):
    """API request model for video analysis."""

    video_url: Optional[str] = None
    save_annotated: bool = True
    include_frame_data: bool = False


class AnalysisResponse(BaseModel):
    """API response model for analysis results."""

    analysis_id: str
    status: AnalysisStatus
    message: str
    results: Optional[dict[str, Any]] = None
