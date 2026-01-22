"""Tests for data models."""

import pytest

from bowling_analyzer.models.frame import Frame, FrameMetadata
from bowling_analyzer.models.pose import Landmark, PoseData, PoseLandmark
from bowling_analyzer.models.tracking import BoundingBox, Detection, Track


class TestFrameMetadata:
    """Tests for FrameMetadata."""

    def test_timestamp_seconds(self):
        """Test timestamp conversion to seconds."""
        metadata = FrameMetadata(
            frame_number=30,
            timestamp_ms=1000.0,
            width=640,
            height=480,
            fps=30.0,
        )
        assert metadata.timestamp_seconds == 1.0

    def test_metadata_properties(self):
        """Test metadata properties."""
        metadata = FrameMetadata(
            frame_number=100,
            timestamp_ms=3333.33,
            width=1920,
            height=1080,
            fps=60.0,
        )
        assert metadata.frame_number == 100
        assert metadata.width == 1920
        assert metadata.height == 1080
        assert metadata.fps == 60.0


class TestFrame:
    """Tests for Frame."""

    def test_frame_properties(self, sample_frame):
        """Test frame properties."""
        assert sample_frame.frame_number == 0
        assert sample_frame.timestamp_ms == 0.0
        assert sample_frame.shape == (480, 640, 3)

    def test_frame_copy(self, sample_frame):
        """Test frame copying."""
        copied = sample_frame.copy()
        assert copied.frame_number == sample_frame.frame_number
        assert copied.image is not sample_frame.image  # Different array


class TestLandmark:
    """Tests for Landmark."""

    def test_to_pixel_coords(self):
        """Test conversion to pixel coordinates."""
        landmark = Landmark(x=0.5, y=0.5, z=0.0, visibility=0.9)
        px, py = landmark.to_pixel_coords(640, 480)
        assert px == 320
        assert py == 240

    def test_is_visible(self):
        """Test visibility check."""
        visible = Landmark(x=0.5, y=0.5, z=0.0, visibility=0.8)
        not_visible = Landmark(x=0.5, y=0.5, z=0.0, visibility=0.3)

        assert visible.is_visible is True
        assert not_visible.is_visible is False


class TestPoseData:
    """Tests for PoseData."""

    def test_get_landmark(self, mock_pose_data):
        """Test getting a specific landmark."""
        landmark = mock_pose_data.get_landmark(PoseLandmark.RIGHT_WRIST)
        assert landmark is not None
        assert landmark.x == 0.6

    def test_get_arm_angle(self, mock_pose_data):
        """Test arm angle calculation."""
        angle = mock_pose_data.get_arm_angle("right")
        assert angle is not None
        assert 0 < angle < 180

    def test_get_knee_angle(self, mock_pose_data):
        """Test knee angle calculation."""
        angle = mock_pose_data.get_knee_angle("right")
        assert angle is not None
        assert 0 < angle < 180


class TestBoundingBox:
    """Tests for BoundingBox."""

    def test_properties(self):
        """Test bounding box properties."""
        bbox = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        assert bbox.width == 100
        assert bbox.height == 100
        assert bbox.center == (150.0, 150.0)
        assert bbox.area == 10000

    def test_iou(self):
        """Test IoU calculation."""
        bbox1 = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        bbox2 = BoundingBox(x1=50, y1=50, x2=150, y2=150)

        iou = bbox1.iou(bbox2)
        assert 0 < iou < 1

        # Same box should have IoU of 1
        assert bbox1.iou(bbox1) == 1.0

        # Non-overlapping boxes should have IoU of 0
        bbox3 = BoundingBox(x1=200, y1=200, x2=300, y2=300)
        assert bbox1.iou(bbox3) == 0.0

    def test_to_formats(self):
        """Test format conversions."""
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)

        assert bbox.to_xyxy() == (10, 20, 110, 120)
        assert bbox.to_xywh() == (10, 20, 100, 100)
        assert bbox.to_int_coords() == (10, 20, 110, 120)


class TestDetection:
    """Tests for Detection."""

    def test_detection_properties(self):
        """Test detection properties."""
        bbox = BoundingBox(x1=100, y1=100, x2=150, y2=150, confidence=0.9)
        detection = Detection(
            frame_number=10,
            timestamp_ms=333.33,
            bounding_box=bbox,
        )

        assert detection.center == (125.0, 125.0)
        assert detection.confidence == 0.9


class TestTrack:
    """Tests for Track."""

    def test_add_detection(self):
        """Test adding detections to track."""
        track = Track(track_id=1)
        bbox = BoundingBox(x1=100, y1=100, x2=150, y2=150)
        detection = Detection(frame_number=0, timestamp_ms=0.0, bounding_box=bbox)

        track.add_detection(detection)

        assert len(track.detections) == 1
        assert detection.track_id == 1
        assert track.frames_since_update == 0

    def test_mark_missed(self):
        """Test marking missed frames."""
        track = Track(track_id=1)
        track.mark_missed()
        track.mark_missed()

        assert track.frames_since_update == 2

    def test_get_trajectory(self):
        """Test trajectory extraction."""
        track = Track(track_id=1)

        for i in range(5):
            bbox = BoundingBox(x1=100 + i * 10, y1=100, x2=150 + i * 10, y2=150)
            detection = Detection(
                frame_number=i,
                timestamp_ms=i * 33.33,
                bounding_box=bbox,
            )
            track.add_detection(detection)

        trajectory = track.get_trajectory()
        assert len(trajectory) == 5
        assert trajectory[0] == (125.0, 125.0)
        assert trajectory[4] == (165.0, 125.0)
