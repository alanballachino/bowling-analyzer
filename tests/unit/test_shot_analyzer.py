"""Tests for shot analyzer module."""

import pytest

from bowling_analyzer.core.shot_analyzer import ShotAnalyzer
from bowling_analyzer.models.analysis import (
    BallMetrics,
    FormAnalysis,
    PoseMetrics,
    ReleaseMetrics,
)
from bowling_analyzer.models.pose import Landmark, PoseData, PoseLandmark
from bowling_analyzer.models.tracking import BoundingBox, Detection, Track


@pytest.fixture
def shot_analyzer(settings):
    """Create shot analyzer instance."""
    return ShotAnalyzer(settings=settings)


@pytest.fixture
def pose_history():
    """Create sample pose history."""
    history = []
    for i in range(30):
        # Simulate arm swing through frames
        wrist_y = 0.7 - 0.3 * abs(15 - i) / 15  # Arc motion

        landmarks = {
            PoseLandmark.RIGHT_SHOULDER: Landmark(x=0.5, y=0.3, z=0.0, visibility=0.9),
            PoseLandmark.RIGHT_ELBOW: Landmark(x=0.55, y=0.45, z=0.0, visibility=0.9),
            PoseLandmark.RIGHT_WRIST: Landmark(x=0.6, y=wrist_y, z=0.0, visibility=0.9),
            PoseLandmark.RIGHT_HIP: Landmark(x=0.5, y=0.55, z=0.0, visibility=0.9),
            PoseLandmark.RIGHT_KNEE: Landmark(x=0.52, y=0.75, z=0.0, visibility=0.9),
            PoseLandmark.RIGHT_ANKLE: Landmark(x=0.54, y=0.9, z=0.0, visibility=0.9),
            PoseLandmark.LEFT_SHOULDER: Landmark(x=0.45, y=0.3, z=0.0, visibility=0.9),
            PoseLandmark.LEFT_HIP: Landmark(x=0.45, y=0.55, z=0.0, visibility=0.9),
            PoseLandmark.LEFT_KNEE: Landmark(x=0.43, y=0.75, z=0.0, visibility=0.9),
            PoseLandmark.LEFT_ANKLE: Landmark(
                x=0.41 + i * 0.01, y=0.9 + 0.02 * (i % 5 == 0), z=0.0, visibility=0.9
            ),
        }

        history.append(
            PoseData(
                frame_number=i,
                timestamp_ms=i * 33.33,
                landmarks=landmarks,
            )
        )

    return history


@pytest.fixture
def ball_track():
    """Create sample ball track."""
    track = Track(track_id=1)

    for i in range(20):
        bbox = BoundingBox(
            x1=100 + i * 20,
            y1=200,
            x2=130 + i * 20,
            y2=230,
            confidence=0.9,
        )
        detection = Detection(
            frame_number=i + 10,
            timestamp_ms=(i + 10) * 33.33,
            bounding_box=bbox,
        )
        track.add_detection(detection)

    return track


class TestShotAnalyzer:
    """Tests for ShotAnalyzer."""

    def test_analyze_pose_data(self, shot_analyzer, pose_history):
        """Test pose data analysis."""
        metrics = shot_analyzer.analyze_pose_data(pose_history)

        assert isinstance(metrics, PoseMetrics)
        assert metrics.step_count >= 0
        assert 0 <= metrics.step_timing_consistency <= 1
        assert 0 <= metrics.balance_score <= 1

    def test_analyze_pose_data_empty(self, shot_analyzer):
        """Test analysis with empty pose history."""
        metrics = shot_analyzer.analyze_pose_data([])

        assert isinstance(metrics, PoseMetrics)
        assert metrics.step_count == 0

    def test_analyze_ball_track(self, shot_analyzer, ball_track):
        """Test ball tracking analysis."""
        metrics = shot_analyzer.analyze_ball_track(ball_track, fps=30.0)

        assert isinstance(metrics, BallMetrics)
        assert len(metrics.trajectory_points) == 20
        assert metrics.average_speed_mph >= 0

    def test_analyze_ball_track_empty(self, shot_analyzer):
        """Test analysis with empty track."""
        empty_track = Track(track_id=1)
        metrics = shot_analyzer.analyze_ball_track(empty_track)

        assert metrics.average_speed_mph == 0
        assert len(metrics.trajectory_points) == 0

    def test_analyze_release(self, shot_analyzer, pose_history, ball_track):
        """Test release analysis."""
        metrics = shot_analyzer.analyze_release(
            pose_history,
            ball_track,
            release_frame=15,
        )

        assert isinstance(metrics, ReleaseMetrics)
        assert metrics.release_frame == 15

    def test_generate_form_analysis(self, shot_analyzer):
        """Test form analysis generation."""
        pose_metrics = PoseMetrics(
            step_count=4,
            step_timing_consistency=0.8,
            average_knee_bend=25.0,
            average_body_lean=15.0,
            balance_score=0.85,
        )
        ball_metrics = BallMetrics(
            average_speed_mph=16.0,
            release_speed_mph=17.0,
        )
        release_metrics = ReleaseMetrics(
            release_frame=20,
            body_position_score=0.75,
        )

        analysis = shot_analyzer.generate_form_analysis(
            pose_metrics,
            ball_metrics,
            release_metrics,
        )

        assert isinstance(analysis, FormAnalysis)
        assert 0 <= analysis.overall_score <= 100
        assert 0 <= analysis.approach_score <= 100
        assert 0 <= analysis.timing_score <= 100
        assert 0 <= analysis.release_score <= 100
        assert 0 <= analysis.follow_through_score <= 100

    def test_recommendations_generation(self, shot_analyzer):
        """Test that recommendations are generated for low scores."""
        pose_metrics = PoseMetrics(
            step_count=2,  # Too few steps
            step_timing_consistency=0.3,  # Poor consistency
            average_knee_bend=5.0,  # Not enough knee bend
            balance_score=0.3,  # Poor balance
        )
        ball_metrics = BallMetrics(average_speed_mph=12.0)  # Low speed
        release_metrics = ReleaseMetrics(body_position_score=0.3)

        analysis = shot_analyzer.generate_form_analysis(
            pose_metrics,
            ball_metrics,
            release_metrics,
        )

        # Should have recommendations for improvement
        assert len(analysis.recommendations) > 0
        assert len(analysis.areas_for_improvement) > 0


class TestPhaseDetection:
    """Tests for bowling phase detection."""

    def test_detect_phases(self, shot_analyzer, pose_history):
        """Test phase detection from pose history."""
        metrics = shot_analyzer.analyze_pose_data(pose_history)

        # Should detect at least some phases
        assert len(metrics.detected_phases) > 0

        # Each phase should have valid frame numbers
        for phase, start, end in metrics.detected_phases:
            assert start <= end
            assert start >= 0
