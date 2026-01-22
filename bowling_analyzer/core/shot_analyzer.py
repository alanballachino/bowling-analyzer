"""Bowling shot analysis engine combining pose and ball tracking data."""

import logging
from typing import Optional

import numpy as np

from bowling_analyzer.config.settings import Settings, get_settings
from bowling_analyzer.models.analysis import (
    BallMetrics,
    BowlingPhase,
    FormAnalysis,
    PoseMetrics,
    ReleaseMetrics,
)
from bowling_analyzer.models.pose import PoseData, PoseLandmark
from bowling_analyzer.models.tracking import Track

logger = logging.getLogger(__name__)


class ShotAnalyzer:
    """Analyzes bowling shots by combining pose and ball tracking data."""

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize the shot analyzer.

        Args:
            settings: Application settings. Uses defaults if not provided.
        """
        self.settings = settings or get_settings()

    def analyze_pose_data(self, pose_history: list[PoseData]) -> PoseMetrics:
        """Analyze pose data to extract bowling metrics.

        Args:
            pose_history: List of PoseData from video frames.

        Returns:
            PoseMetrics with analysis results.
        """
        metrics = PoseMetrics()

        if not pose_history:
            return metrics

        # Detect approach and release frames
        metrics.approach_start_frame = self._detect_approach_start(pose_history)
        metrics.release_frame = self._detect_release_frame(pose_history)
        metrics.follow_through_end_frame = (
            pose_history[-1].frame_number if pose_history else None
        )

        # Analyze steps
        step_frames = self._detect_steps(pose_history)
        metrics.step_count = len(step_frames)

        if len(step_frames) > 1:
            intervals = [step_frames[i] - step_frames[i - 1] for i in range(1, len(step_frames))]
            avg_interval = np.mean(intervals) if intervals else 0
            std_interval = np.std(intervals) if intervals else 0
            metrics.step_timing_consistency = max(
                0, 1 - std_interval / (avg_interval + 1e-6)
            )
            metrics.approach_tempo_ms = avg_interval * (1000 / 30)  # Assuming 30fps

        # Calculate body position metrics
        knee_angles = []
        body_leans = []
        arm_angles = []

        for pose in pose_history:
            knee = pose.get_knee_angle("left")
            if knee:
                knee_angles.append(knee)

            lean = pose.get_body_lean_angle()
            if lean:
                body_leans.append(lean)

            arm = pose.get_arm_angle("right")
            if arm:
                arm_angles.append(arm)

        if knee_angles:
            metrics.average_knee_bend = 180 - np.mean(knee_angles)

        if body_leans:
            metrics.average_body_lean = np.mean(body_leans)

        # Analyze arm swing
        if arm_angles:
            metrics.elbow_angle_at_release = arm_angles[-1] if arm_angles else 0

        # Calculate backswing height
        metrics.backswing_height = self._calculate_backswing_height(pose_history)

        # Calculate arm swing consistency
        metrics.arm_swing_plane_consistency = self._calculate_swing_consistency(
            pose_history
        )

        # Shoulder alignment
        metrics.shoulder_alignment_score = self._calculate_shoulder_alignment(
            pose_history
        )

        # Balance score
        metrics.balance_score = self._calculate_balance_score(pose_history)

        # Detect phases
        metrics.detected_phases = self._detect_phases(pose_history)

        return metrics

    def analyze_ball_track(
        self,
        track: Track,
        pixels_per_foot: float = 10.0,
        fps: float = 30.0,
    ) -> BallMetrics:
        """Analyze ball tracking data.

        Args:
            track: Ball track from video.
            pixels_per_foot: Calibration for distance conversion.
            fps: Video frame rate.

        Returns:
            BallMetrics with analysis results.
        """
        metrics = BallMetrics()

        if not track or len(track.detections) < 2:
            return metrics

        # Get trajectory points
        metrics.trajectory_points = track.get_trajectory()

        # Calculate speeds
        speeds = track.get_speeds(fps, pixels_per_foot)
        fps_to_mph = 0.681818

        if speeds:
            metrics.average_speed_mph = np.mean(speeds) * fps_to_mph
            metrics.max_speed_mph = np.max(speeds) * fps_to_mph
            metrics.release_speed_mph = speeds[0] * fps_to_mph
            if len(speeds) > 5:
                metrics.speed_at_pins_mph = np.mean(speeds[-5:]) * fps_to_mph

        # Release and breakpoint positions
        if track.detections:
            first_det = track.detections[0]
            metrics.release_position = first_det.center

            # Find breakpoint (point of maximum curvature)
            if len(metrics.trajectory_points) > 10:
                breakpoint = self._find_breakpoint(metrics.trajectory_points)
                if breakpoint:
                    metrics.breakpoint_position = breakpoint

        # Calculate entry angle
        if len(metrics.trajectory_points) >= 5:
            metrics.entry_angle_degrees = self._calculate_entry_angle(
                metrics.trajectory_points
            )

        # Calculate hook/curvature
        metrics.ball_path_curvature = self._calculate_curvature(
            metrics.trajectory_points
        )

        return metrics

    def analyze_release(
        self,
        pose_history: list[PoseData],
        ball_track: Optional[Track],
        release_frame: Optional[int],
    ) -> ReleaseMetrics:
        """Analyze the release point.

        Args:
            pose_history: Pose data history.
            ball_track: Ball tracking data.
            release_frame: Detected release frame.

        Returns:
            ReleaseMetrics with analysis results.
        """
        metrics = ReleaseMetrics()

        if not pose_history:
            return metrics

        metrics.release_frame = release_frame

        if release_frame is not None:
            # Find pose at release
            release_pose = None
            for pose in pose_history:
                if pose.frame_number == release_frame:
                    release_pose = pose
                    break

            if release_pose:
                metrics.release_timestamp_ms = release_pose.timestamp_ms

                # Get wrist position at release
                wrist = release_pose.landmarks.get(PoseLandmark.RIGHT_WRIST)
                if wrist:
                    metrics.wrist_position = (wrist.x, wrist.y)

                # Get arm angle at release
                arm_angle = release_pose.get_arm_angle("right")
                if arm_angle:
                    metrics.release_angle = arm_angle

                # Get slide foot position
                ankle = release_pose.landmarks.get(PoseLandmark.LEFT_ANKLE)
                if ankle:
                    metrics.slide_foot_position = (ankle.x, ankle.y)

                # Calculate body position score at release
                metrics.body_position_score = self._score_release_position(
                    release_pose
                )

        # Calculate time from approach start
        if pose_history and release_frame:
            approach_start = self._detect_approach_start(pose_history)
            if approach_start and release_frame > approach_start:
                start_pose = next(
                    (p for p in pose_history if p.frame_number == approach_start),
                    None,
                )
                release_pose = next(
                    (p for p in pose_history if p.frame_number == release_frame),
                    None,
                )
                if start_pose and release_pose:
                    metrics.time_from_approach_start_ms = (
                        release_pose.timestamp_ms - start_pose.timestamp_ms
                    )

        return metrics

    def generate_form_analysis(
        self,
        pose_metrics: PoseMetrics,
        ball_metrics: BallMetrics,
        release_metrics: ReleaseMetrics,
    ) -> FormAnalysis:
        """Generate overall form analysis with recommendations.

        Args:
            pose_metrics: Pose analysis results.
            ball_metrics: Ball tracking results.
            release_metrics: Release analysis results.

        Returns:
            FormAnalysis with scores and recommendations.
        """
        analysis = FormAnalysis()

        # Calculate individual scores
        analysis.approach_score = self._score_approach(pose_metrics)
        analysis.timing_score = self._score_timing(pose_metrics)
        analysis.release_score = self._score_release(release_metrics)
        analysis.follow_through_score = self._score_follow_through(pose_metrics)

        # Calculate overall score
        weights = {
            "approach": 0.25,
            "timing": 0.25,
            "release": 0.30,
            "follow_through": 0.20,
        }

        analysis.overall_score = (
            analysis.approach_score * weights["approach"]
            + analysis.timing_score * weights["timing"]
            + analysis.release_score * weights["release"]
            + analysis.follow_through_score * weights["follow_through"]
        )

        # Identify strengths
        if analysis.approach_score >= 80:
            analysis.strengths.append("Consistent approach footwork")
        if analysis.timing_score >= 80:
            analysis.strengths.append("Good timing and rhythm")
        if analysis.release_score >= 80:
            analysis.strengths.append("Clean release mechanics")
        if analysis.follow_through_score >= 80:
            analysis.strengths.append("Strong follow-through")
        if pose_metrics.balance_score >= 0.8:
            analysis.strengths.append("Excellent balance throughout delivery")
        if ball_metrics.average_speed_mph >= 16:
            analysis.strengths.append("Good ball speed")

        # Identify areas for improvement
        if analysis.approach_score < 60:
            analysis.areas_for_improvement.append("Approach consistency needs work")
        if analysis.timing_score < 60:
            analysis.areas_for_improvement.append("Timing between steps and arm swing")
        if analysis.release_score < 60:
            analysis.areas_for_improvement.append("Release point and angle")
        if analysis.follow_through_score < 60:
            analysis.areas_for_improvement.append("Follow-through extension")

        if pose_metrics.average_knee_bend < 15:
            analysis.areas_for_improvement.append("Increase knee bend at release")
        if pose_metrics.balance_score < 0.5:
            analysis.areas_for_improvement.append("Work on maintaining balance")

        # Generate recommendations
        analysis.recommendations = self._generate_recommendations(
            pose_metrics, ball_metrics, release_metrics, analysis
        )

        return analysis

    def _detect_approach_start(self, pose_history: list[PoseData]) -> Optional[int]:
        """Detect when the approach begins."""
        if len(pose_history) < 5:
            return None

        # Look for first significant hip movement
        for i in range(1, len(pose_history)):
            prev = pose_history[i - 1]
            curr = pose_history[i]

            prev_hip = prev.landmarks.get(PoseLandmark.RIGHT_HIP)
            curr_hip = curr.landmarks.get(PoseLandmark.RIGHT_HIP)

            if prev_hip and curr_hip:
                movement = abs(curr_hip.x - prev_hip.x)
                if movement > 0.01:  # Threshold for movement start
                    return max(0, curr.frame_number - 5)

        return pose_history[0].frame_number

    def _detect_release_frame(self, pose_history: list[PoseData]) -> Optional[int]:
        """Detect the release frame based on wrist position and velocity."""
        if len(pose_history) < 5:
            return None

        max_velocity = 0.0
        release_frame = None

        for i in range(1, len(pose_history)):
            prev = pose_history[i - 1]
            curr = pose_history[i]

            prev_wrist = prev.landmarks.get(PoseLandmark.RIGHT_WRIST)
            curr_wrist = curr.landmarks.get(PoseLandmark.RIGHT_WRIST)

            if prev_wrist and curr_wrist:
                dx = curr_wrist.x - prev_wrist.x
                dy = curr_wrist.y - prev_wrist.y
                velocity = np.sqrt(dx**2 + dy**2)

                # Release occurs during downward motion near the bottom
                if velocity > max_velocity and dy > 0 and curr_wrist.y > 0.6:
                    max_velocity = velocity
                    release_frame = curr.frame_number

        return release_frame

    def _detect_steps(self, pose_history: list[PoseData]) -> list[int]:
        """Detect step frames from ankle movements."""
        step_frames = []
        threshold = 0.015

        for i in range(1, len(pose_history)):
            prev = pose_history[i - 1]
            curr = pose_history[i]

            for landmark_type in [PoseLandmark.LEFT_ANKLE, PoseLandmark.RIGHT_ANKLE]:
                prev_ankle = prev.landmarks.get(landmark_type)
                curr_ankle = curr.landmarks.get(landmark_type)

                if prev_ankle and curr_ankle:
                    dy = curr_ankle.y - prev_ankle.y
                    if dy > threshold:
                        if not step_frames or curr.frame_number - step_frames[-1] > 5:
                            step_frames.append(curr.frame_number)
                        break

        return step_frames

    def _calculate_backswing_height(self, pose_history: list[PoseData]) -> float:
        """Calculate maximum backswing height (normalized 0-1)."""
        min_wrist_y = 1.0

        for pose in pose_history:
            wrist = pose.landmarks.get(PoseLandmark.RIGHT_WRIST)
            if wrist and wrist.y < min_wrist_y:
                min_wrist_y = wrist.y

        # Lower y means higher position (0 is top of frame)
        return 1.0 - min_wrist_y

    def _calculate_swing_consistency(self, pose_history: list[PoseData]) -> float:
        """Calculate arm swing plane consistency."""
        if len(pose_history) < 5:
            return 0.0

        # Measure deviation from a vertical plane
        x_positions = []
        for pose in pose_history:
            wrist = pose.landmarks.get(PoseLandmark.RIGHT_WRIST)
            shoulder = pose.landmarks.get(PoseLandmark.RIGHT_SHOULDER)

            if wrist and shoulder:
                x_positions.append(wrist.x - shoulder.x)

        if not x_positions:
            return 0.0

        # Lower std deviation = more consistent
        std = np.std(x_positions)
        return max(0, 1 - std * 10)

    def _calculate_shoulder_alignment(self, pose_history: list[PoseData]) -> float:
        """Calculate shoulder alignment score."""
        if not pose_history:
            return 0.0

        alignment_scores = []
        for pose in pose_history:
            left_shoulder = pose.landmarks.get(PoseLandmark.LEFT_SHOULDER)
            right_shoulder = pose.landmarks.get(PoseLandmark.RIGHT_SHOULDER)

            if left_shoulder and right_shoulder:
                # Check if shoulders are level (y difference should be small)
                y_diff = abs(left_shoulder.y - right_shoulder.y)
                score = max(0, 1 - y_diff * 10)
                alignment_scores.append(score)

        return np.mean(alignment_scores) if alignment_scores else 0.0

    def _calculate_balance_score(self, pose_history: list[PoseData]) -> float:
        """Calculate overall balance score."""
        if not pose_history:
            return 0.0

        balance_scores = []
        for pose in pose_history:
            left_hip = pose.landmarks.get(PoseLandmark.LEFT_HIP)
            right_hip = pose.landmarks.get(PoseLandmark.RIGHT_HIP)

            if left_hip and right_hip:
                hip_x = (left_hip.x + right_hip.x) / 2

                left_ankle = pose.landmarks.get(PoseLandmark.LEFT_ANKLE)
                right_ankle = pose.landmarks.get(PoseLandmark.RIGHT_ANKLE)

                if left_ankle and right_ankle:
                    foot_x = (left_ankle.x + right_ankle.x) / 2
                    offset = abs(hip_x - foot_x)
                    score = max(0, 1 - offset * 5)
                    balance_scores.append(score)

        return np.mean(balance_scores) if balance_scores else 0.0

    def _detect_phases(
        self, pose_history: list[PoseData]
    ) -> list[tuple[BowlingPhase, int, int]]:
        """Detect bowling phases from pose history."""
        phases = []

        if not pose_history:
            return phases

        current_phase = BowlingPhase.STANCE
        phase_start = pose_history[0].frame_number

        for i, pose in enumerate(pose_history):
            wrist = pose.landmarks.get(PoseLandmark.RIGHT_WRIST)
            shoulder = pose.landmarks.get(PoseLandmark.RIGHT_SHOULDER)
            hip = pose.landmarks.get(PoseLandmark.RIGHT_HIP)

            if not all([wrist, shoulder, hip]):
                continue

            # Determine phase based on arm position
            wrist_y = wrist.y  # type: ignore
            shoulder_y = shoulder.y  # type: ignore
            hip_y = hip.y  # type: ignore

            if wrist_y > hip_y:
                new_phase = BowlingPhase.DOWNSWING
            elif wrist_y < shoulder_y - 0.1:
                new_phase = BowlingPhase.BACKSWING
            elif wrist_y > shoulder_y + 0.1:
                lean = pose.get_body_lean_angle()
                if lean and lean > 20:
                    new_phase = BowlingPhase.FOLLOW_THROUGH
                else:
                    new_phase = BowlingPhase.FORWARD_SWING
            else:
                new_phase = current_phase

            if new_phase != current_phase:
                phases.append((current_phase, phase_start, pose.frame_number))
                current_phase = new_phase
                phase_start = pose.frame_number

        # Add final phase
        if pose_history:
            phases.append((current_phase, phase_start, pose_history[-1].frame_number))

        return phases

    def _find_breakpoint(
        self, trajectory: list[tuple[float, float]]
    ) -> Optional[tuple[float, float]]:
        """Find the breakpoint (maximum curvature) in the ball trajectory."""
        if len(trajectory) < 10:
            return None

        max_curvature = 0.0
        breakpoint = None

        for i in range(2, len(trajectory) - 2):
            p1 = trajectory[i - 2]
            p2 = trajectory[i]
            p3 = trajectory[i + 2]

            # Calculate curvature using three points
            v1 = (p2[0] - p1[0], p2[1] - p1[1])
            v2 = (p3[0] - p2[0], p3[1] - p2[1])

            cross = v1[0] * v2[1] - v1[1] * v2[0]
            curvature = abs(cross)

            if curvature > max_curvature:
                max_curvature = curvature
                breakpoint = p2

        return breakpoint

    def _calculate_entry_angle(self, trajectory: list[tuple[float, float]]) -> float:
        """Calculate the entry angle at the pins."""
        if len(trajectory) < 5:
            return 0.0

        # Use last 5 points
        end_points = trajectory[-5:]
        dx = end_points[-1][0] - end_points[0][0]
        dy = end_points[-1][1] - end_points[0][1]

        angle = np.degrees(np.arctan2(dx, dy))
        return abs(angle)

    def _calculate_curvature(self, trajectory: list[tuple[float, float]]) -> float:
        """Calculate overall path curvature (hook amount)."""
        if len(trajectory) < 3:
            return 0.0

        # Measure deviation from straight line
        start = trajectory[0]
        end = trajectory[-1]

        max_deviation = 0.0
        for point in trajectory:
            # Calculate perpendicular distance from line
            line_len = np.sqrt((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2)
            if line_len == 0:
                continue

            dist = abs(
                (end[0] - start[0]) * (start[1] - point[1])
                - (start[0] - point[0]) * (end[1] - start[1])
            ) / line_len

            if dist > max_deviation:
                max_deviation = dist

        return max_deviation

    def _score_release_position(self, pose: PoseData) -> float:
        """Score the body position at release."""
        score = 0.0
        max_score = 100.0

        # Check knee bend
        knee_angle = pose.get_knee_angle("left")
        if knee_angle and 130 < knee_angle < 160:
            score += 25

        # Check body lean
        lean = pose.get_body_lean_angle()
        if lean and 10 < lean < 30:
            score += 25

        # Check arm extension
        arm_angle = pose.get_arm_angle("right")
        if arm_angle and arm_angle > 150:
            score += 25

        # Check balance
        left_hip = pose.landmarks.get(PoseLandmark.LEFT_HIP)
        left_ankle = pose.landmarks.get(PoseLandmark.LEFT_ANKLE)
        if left_hip and left_ankle:
            offset = abs(left_hip.x - left_ankle.x)
            if offset < 0.1:
                score += 25

        return score / max_score

    def _score_approach(self, metrics: PoseMetrics) -> float:
        """Score the approach quality."""
        score = 50.0

        # Step count (4-5 steps is ideal)
        if 4 <= metrics.step_count <= 5:
            score += 20
        elif metrics.step_count == 3 or metrics.step_count == 6:
            score += 10

        # Timing consistency
        score += metrics.step_timing_consistency * 30

        return min(100, score)

    def _score_timing(self, metrics: PoseMetrics) -> float:
        """Score the timing and rhythm."""
        score = 50.0

        score += metrics.step_timing_consistency * 25
        score += metrics.arm_swing_plane_consistency * 25

        return min(100, score)

    def _score_release(self, metrics: ReleaseMetrics) -> float:
        """Score the release."""
        score = 50.0

        score += metrics.body_position_score * 50

        return min(100, score)

    def _score_follow_through(self, metrics: PoseMetrics) -> float:
        """Score the follow-through."""
        score = 50.0

        score += metrics.balance_score * 25
        score += min(25, metrics.finish_position_hold_frames)

        return min(100, score)

    def _generate_recommendations(
        self,
        pose_metrics: PoseMetrics,
        ball_metrics: BallMetrics,
        release_metrics: ReleaseMetrics,
        analysis: FormAnalysis,
    ) -> list[str]:
        """Generate specific recommendations based on analysis."""
        recommendations = []

        # Approach recommendations
        if pose_metrics.step_count < 4:
            recommendations.append(
                "Consider adding more steps to your approach for better timing"
            )
        elif pose_metrics.step_count > 5:
            recommendations.append(
                "Try reducing the number of approach steps for more consistency"
            )

        if pose_metrics.step_timing_consistency < 0.6:
            recommendations.append(
                "Practice a consistent tempo in your approach - "
                "try counting steps or using a metronome"
            )

        # Body position recommendations
        if pose_metrics.average_knee_bend < 15:
            recommendations.append(
                "Increase knee bend at release for better leverage and accuracy"
            )

        if pose_metrics.average_body_lean < 10:
            recommendations.append(
                "Lean more into your shot at release for better power transfer"
            )
        elif pose_metrics.average_body_lean > 40:
            recommendations.append(
                "Reduce forward lean to maintain better balance"
            )

        # Arm swing recommendations
        if pose_metrics.arm_swing_plane_consistency < 0.5:
            recommendations.append(
                "Work on keeping your arm swing in a straight line - "
                "avoid wrapping or drifting"
            )

        if pose_metrics.backswing_height < 0.3:
            recommendations.append(
                "Try increasing your backswing height for more power"
            )

        # Balance recommendations
        if pose_metrics.balance_score < 0.5:
            recommendations.append(
                "Focus on maintaining balance - practice holding your finish position"
            )

        # Ball speed recommendations
        if ball_metrics.average_speed_mph > 0:
            if ball_metrics.average_speed_mph < 14:
                recommendations.append(
                    "Work on generating more ball speed through your approach and swing"
                )
            elif ball_metrics.average_speed_mph > 20:
                recommendations.append(
                    "Consider reducing ball speed slightly for better control"
                )

        return recommendations
