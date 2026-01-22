"""Pytest configuration and fixtures."""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from bowling_analyzer.config.settings import Settings
from bowling_analyzer.models.frame import Frame, FrameMetadata


@pytest.fixture
def settings() -> Settings:
    """Create test settings."""
    return Settings(
        max_video_size_mb=10,
        pose_model_complexity=0,  # Use lite model for tests
        ball_detection_confidence=0.3,
    )


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_frame() -> Frame:
    """Create a sample frame for testing."""
    # Create a simple test image
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    # Add some content
    cv2.circle(image, (320, 240), 50, (255, 255, 255), -1)

    metadata = FrameMetadata(
        frame_number=0,
        timestamp_ms=0.0,
        width=640,
        height=480,
        fps=30.0,
    )

    return Frame(image=image, metadata=metadata)


@pytest.fixture
def sample_video_path(temp_dir: Path) -> Path:
    """Create a sample video file for testing."""
    video_path = temp_dir / "test_video.mp4"

    # Create a simple test video
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 30, (640, 480))

    # Write some frames
    for i in range(30):  # 1 second of video
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Add a moving circle to simulate ball
        x = 100 + i * 10
        cv2.circle(frame, (x, 240), 20, (0, 0, 255), -1)
        writer.write(frame)

    writer.release()

    return video_path


@pytest.fixture
def mock_pose_data():
    """Create mock pose data for testing."""
    from bowling_analyzer.models.pose import Landmark, PoseData, PoseLandmark

    landmarks = {
        PoseLandmark.RIGHT_SHOULDER: Landmark(x=0.5, y=0.3, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_ELBOW: Landmark(x=0.55, y=0.45, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_WRIST: Landmark(x=0.6, y=0.6, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_HIP: Landmark(x=0.5, y=0.55, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_KNEE: Landmark(x=0.52, y=0.75, z=0.0, visibility=0.9),
        PoseLandmark.RIGHT_ANKLE: Landmark(x=0.54, y=0.9, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_SHOULDER: Landmark(x=0.45, y=0.3, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_HIP: Landmark(x=0.45, y=0.55, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_KNEE: Landmark(x=0.43, y=0.75, z=0.0, visibility=0.9),
        PoseLandmark.LEFT_ANKLE: Landmark(x=0.41, y=0.9, z=0.0, visibility=0.9),
    }

    return PoseData(
        frame_number=0,
        timestamp_ms=0.0,
        landmarks=landmarks,
    )
