"""API request models."""

from typing import Optional

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """Request model for video analysis."""

    save_annotated: bool = Field(
        default=True,
        description="Whether to save an annotated version of the video",
    )
    include_frame_data: bool = Field(
        default=False,
        description="Whether to include per-frame analysis data",
    )


class AnalyzeURLRequest(BaseModel):
    """Request model for analyzing video from URL."""

    video_url: str = Field(
        ...,
        description="URL of the video to analyze",
    )
    save_annotated: bool = Field(
        default=True,
        description="Whether to save an annotated version of the video",
    )
    include_frame_data: bool = Field(
        default=False,
        description="Whether to include per-frame analysis data",
    )


class CalibrationRequest(BaseModel):
    """Request model for lane calibration."""

    lane_width_inches: float = Field(
        default=42.0,
        description="Width of the lane in inches for calibration",
    )
    reference_points: Optional[list[tuple[float, float]]] = Field(
        default=None,
        description="Reference points for manual calibration",
    )
