"""Application settings and configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Video Processing Settings
    max_video_size_mb: int = Field(default=500, description="Maximum video file size in MB")
    supported_formats: list[str] = Field(
        default=["mp4", "avi", "mov", "mkv", "webm"],
        description="Supported video formats",
    )
    frame_skip: int = Field(
        default=1, description="Process every Nth frame (1 = all frames)"
    )
    max_resolution: tuple[int, int] = Field(
        default=(1920, 1080), description="Maximum resolution for processing"
    )

    # Pose Detection Settings
    pose_model_complexity: Literal[0, 1, 2] = Field(
        default=1, description="MediaPipe pose model complexity (0=lite, 1=full, 2=heavy)"
    )
    pose_confidence_threshold: float = Field(
        default=0.5, description="Minimum confidence for pose detection"
    )
    pose_tracking_confidence: float = Field(
        default=0.5, description="Minimum confidence for pose tracking"
    )
    enable_pose_segmentation: bool = Field(
        default=False, description="Enable pose segmentation mask"
    )

    # Ball Detection Settings
    ball_detection_confidence: float = Field(
        default=0.6, description="Minimum confidence for ball detection"
    )
    ball_tracking_max_age: int = Field(
        default=30, description="Maximum frames to keep tracking without detection"
    )
    ball_iou_threshold: float = Field(
        default=0.3, description="IOU threshold for ball tracking"
    )
    yolo_model: str = Field(
        default="yolov8n.pt", description="YOLO model to use for object detection"
    )

    # Analysis Settings
    lane_length_feet: float = Field(
        default=60.0, description="Standard bowling lane length in feet"
    )
    calibration_method: Literal["auto", "manual", "reference"] = Field(
        default="auto", description="Method for distance calibration"
    )
    speed_smoothing_window: int = Field(
        default=5, description="Window size for speed smoothing"
    )

    # API Settings
    api_host: str = Field(default="0.0.0.0", description="API server host")
    api_port: int = Field(default=8000, description="API server port")
    api_workers: int = Field(default=1, description="Number of API workers")
    upload_dir: Path = Field(
        default=Path("uploads"), description="Directory for uploaded videos"
    )
    results_dir: Path = Field(
        default=Path("results"), description="Directory for analysis results"
    )
    max_concurrent_analyses: int = Field(
        default=2, description="Maximum concurrent video analyses"
    )

    # Output Settings
    save_annotated_video: bool = Field(
        default=True, description="Save video with annotations"
    )
    annotation_fps: int = Field(
        default=30, description="FPS for annotated output video"
    )
    visualization_colors: dict[str, tuple[int, int, int]] = Field(
        default={
            "pose": (0, 255, 0),       # Green
            "ball": (255, 0, 0),       # Blue (BGR)
            "trajectory": (0, 165, 255), # Orange
            "text": (255, 255, 255),   # White
        },
        description="Colors for visualization (BGR format)",
    )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
