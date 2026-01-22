"""Pose tracking module using MediaPipe for body movement analysis."""

import logging
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray

from bowling_analyzer.config.settings import Settings, get_settings
from bowling_analyzer.models.frame import Frame
from bowling_analyzer.models.pose import Landmark, PoseData, PoseLandmark

logger = logging.getLogger(__name__)


class PoseTracker:
    """Tracks human pose using MediaPipe Pose solution.

    This provides functionality similar to professional sports analysis software
    like Dartfish, Kinovea, and Coach's Eye for tracking body movements.
    """

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize the pose tracker.

        Args:
            settings: Application settings. Uses defaults if not provided.
        """
        self.settings = settings or get_settings()

        # Initialize MediaPipe Pose
        self._mp_pose = mp.solutions.pose
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles

        self._pose: Optional[mp.solutions.pose.Pose] = None
        self._pose_history: list[PoseData] = []

    def initialize(self) -> None:
        """Initialize the pose detection model."""
        self._pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.settings.pose_model_complexity,
            enable_segmentation=self.settings.enable_pose_segmentation,
            min_detection_confidence=self.settings.pose_confidence_threshold,
            min_tracking_confidence=self.settings.pose_tracking_confidence,
        )
        self._pose_history = []
        logger.info("Pose tracker initialized")

    def close(self) -> None:
        """Release resources."""
        if self._pose is not None:
            self._pose.close()
            self._pose = None
        logger.info("Pose tracker closed")

    def process_frame(self, frame: Frame) -> Optional[PoseData]:
        """Process a single frame for pose detection.

        Args:
            frame: Input video frame.

        Returns:
            PoseData if pose detected, None otherwise.
        """
        if self._pose is None:
            self.initialize()

        assert self._pose is not None

        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)

        # Process the frame
        results = self._pose.process(rgb_image)

        if not results.pose_landmarks:
            return None

        # Extract landmarks
        landmarks = self._extract_landmarks(results.pose_landmarks)

        # Extract world landmarks if available
        world_landmarks = None
        if results.pose_world_landmarks:
            world_landmarks = self._extract_landmarks(results.pose_world_landmarks)

        pose_data = PoseData(
            frame_number=frame.frame_number,
            timestamp_ms=frame.timestamp_ms,
            landmarks=landmarks,
            world_landmarks=world_landmarks,
        )

        self._pose_history.append(pose_data)

        return pose_data

    def _extract_landmarks(
        self, landmarks: mp.framework.formats.landmark_pb2.NormalizedLandmarkList
    ) -> dict[PoseLandmark, Landmark]:
        """Extract landmarks from MediaPipe result.

        Args:
            landmarks: MediaPipe landmark list.

        Returns:
            Dictionary mapping PoseLandmark to Landmark.
        """
        result = {}

        for idx, landmark in enumerate(landmarks.landmark):
            try:
                pose_landmark = PoseLandmark(idx)
                result[pose_landmark] = Landmark(
                    x=landmark.x,
                    y=landmark.y,
                    z=landmark.z,
                    visibility=landmark.visibility,
                )
            except ValueError:
                # Unknown landmark index
                continue

        return result

    def draw_pose(
        self,
        frame: Frame,
        pose_data: Optional[PoseData] = None,
        draw_landmarks: bool = True,
        draw_connections: bool = True,
        landmark_color: tuple[int, int, int] = (0, 255, 0),
        connection_color: tuple[int, int, int] = (0, 255, 0),
    ) -> NDArray[np.uint8]:
        """Draw pose annotations on a frame.

        Args:
            frame: Input frame.
            pose_data: Pose data to draw. If None, uses last detected pose.
            draw_landmarks: Whether to draw landmark points.
            draw_connections: Whether to draw skeleton connections.
            landmark_color: Color for landmarks (BGR).
            connection_color: Color for connections (BGR).

        Returns:
            Annotated image.
        """
        image = frame.image.copy()

        if pose_data is None and self._pose_history:
            pose_data = self._pose_history[-1]

        if pose_data is None:
            return image

        h, w = image.shape[:2]

        # Draw connections
        if draw_connections:
            connections = self._mp_pose.POSE_CONNECTIONS
            for connection in connections:
                start_idx, end_idx = connection
                try:
                    start_landmark = pose_data.landmarks.get(PoseLandmark(start_idx))
                    end_landmark = pose_data.landmarks.get(PoseLandmark(end_idx))

                    if start_landmark and end_landmark:
                        if start_landmark.visibility > 0.5 and end_landmark.visibility > 0.5:
                            start_point = start_landmark.to_pixel_coords(w, h)
                            end_point = end_landmark.to_pixel_coords(w, h)
                            cv2.line(image, start_point, end_point, connection_color, 2)
                except ValueError:
                    continue

        # Draw landmarks
        if draw_landmarks:
            for landmark_type, landmark in pose_data.landmarks.items():
                if landmark.visibility > 0.5:
                    point = landmark.to_pixel_coords(w, h)
                    cv2.circle(image, point, 5, landmark_color, -1)
                    cv2.circle(image, point, 7, (0, 0, 0), 1)

        return image

    def get_pose_history(self) -> list[PoseData]:
        """Get the history of detected poses.

        Returns:
            List of PoseData for all processed frames.
        """
        return self._pose_history.copy()

    def clear_history(self) -> None:
        """Clear the pose history."""
        self._pose_history = []

    def detect_bowling_phases(self) -> list[tuple[str, int, int]]:
        """Detect bowling phases from pose history.

        Returns:
            List of (phase_name, start_frame, end_frame) tuples.
        """
        if len(self._pose_history) < 10:
            return []

        phases = []
        current_phase = "stance"
        phase_start = self._pose_history[0].frame_number if self._pose_history else 0

        for i, pose in enumerate(self._pose_history):
            # Analyze pose to determine phase
            new_phase = self._classify_phase(pose, i)

            if new_phase != current_phase:
                phases.append((current_phase, phase_start, pose.frame_number))
                current_phase = new_phase
                phase_start = pose.frame_number

        # Add final phase
        if self._pose_history:
            phases.append((current_phase, phase_start, self._pose_history[-1].frame_number))

        return phases

    def _classify_phase(self, pose: PoseData, index: int) -> str:
        """Classify the bowling phase from pose data.

        Args:
            pose: Current pose data.
            index: Index in history.

        Returns:
            Phase name.
        """
        # Get key landmarks
        right_wrist = pose.landmarks.get(PoseLandmark.RIGHT_WRIST)
        right_shoulder = pose.landmarks.get(PoseLandmark.RIGHT_SHOULDER)
        right_hip = pose.landmarks.get(PoseLandmark.RIGHT_HIP)

        if not all([right_wrist, right_shoulder, right_hip]):
            return "unknown"

        # Calculate relative positions
        wrist_y = right_wrist.y  # type: ignore
        shoulder_y = right_shoulder.y  # type: ignore
        hip_y = right_hip.y  # type: ignore

        # Simple phase detection based on arm position
        # (In reality, this would be more sophisticated)

        if wrist_y > hip_y:
            # Hand below hip
            if index > 0:
                prev_pose = self._pose_history[index - 1]
                prev_wrist = prev_pose.landmarks.get(PoseLandmark.RIGHT_WRIST)
                if prev_wrist and prev_wrist.y < wrist_y:
                    return "downswing"
            return "stance"

        elif wrist_y < shoulder_y:
            # Hand above shoulder (backswing)
            return "backswing"

        else:
            # Hand between hip and shoulder
            body_lean = pose.get_body_lean_angle()
            if body_lean and body_lean > 15:
                return "follow_through"
            return "forward_swing"

    def estimate_release_frame(self) -> Optional[int]:
        """Estimate the frame where the ball is released.

        Returns:
            Frame number of estimated release, or None.
        """
        if len(self._pose_history) < 5:
            return None

        # Look for the transition from forward swing to follow-through
        # This is characterized by rapid wrist movement and body position changes

        max_wrist_velocity = 0.0
        release_frame = None

        for i in range(1, len(self._pose_history)):
            prev = self._pose_history[i - 1]
            curr = self._pose_history[i]

            prev_wrist = prev.landmarks.get(PoseLandmark.RIGHT_WRIST)
            curr_wrist = curr.landmarks.get(PoseLandmark.RIGHT_WRIST)

            if prev_wrist and curr_wrist:
                # Calculate wrist velocity
                dx = curr_wrist.x - prev_wrist.x
                dy = curr_wrist.y - prev_wrist.y
                velocity = np.sqrt(dx**2 + dy**2)

                # Look for peak velocity during downward motion
                if velocity > max_wrist_velocity and dy > 0:
                    max_wrist_velocity = velocity
                    release_frame = curr.frame_number

        return release_frame

    def calculate_approach_metrics(self) -> dict[str, float]:
        """Calculate metrics for the bowling approach.

        Returns:
            Dictionary of approach metrics.
        """
        if len(self._pose_history) < 10:
            return {}

        metrics = {}

        # Calculate step count and timing
        step_frames = self._detect_steps()
        metrics["step_count"] = len(step_frames)

        if len(step_frames) > 1:
            step_intervals = [
                step_frames[i] - step_frames[i - 1] for i in range(1, len(step_frames))
            ]
            avg_interval = np.mean(step_intervals)
            std_interval = np.std(step_intervals)
            metrics["step_timing_consistency"] = max(0, 1 - std_interval / (avg_interval + 1e-6))

        # Calculate average knee bend
        knee_angles = []
        for pose in self._pose_history:
            angle = pose.get_knee_angle("left")
            if angle:
                knee_angles.append(angle)
        if knee_angles:
            metrics["average_knee_bend"] = 180 - np.mean(knee_angles)

        # Calculate body lean
        lean_angles = []
        for pose in self._pose_history:
            angle = pose.get_body_lean_angle()
            if angle:
                lean_angles.append(angle)
        if lean_angles:
            metrics["average_body_lean"] = np.mean(lean_angles)

        return metrics

    def _detect_steps(self) -> list[int]:
        """Detect step frames from pose history.

        Returns:
            List of frame numbers where steps occur.
        """
        step_frames = []

        for i in range(1, len(self._pose_history)):
            prev = self._pose_history[i - 1]
            curr = self._pose_history[i]

            # Get ankle positions
            prev_left = prev.landmarks.get(PoseLandmark.LEFT_ANKLE)
            curr_left = curr.landmarks.get(PoseLandmark.LEFT_ANKLE)
            prev_right = prev.landmarks.get(PoseLandmark.RIGHT_ANKLE)
            curr_right = curr.landmarks.get(PoseLandmark.RIGHT_ANKLE)

            if all([prev_left, curr_left, prev_right, curr_right]):
                # Detect step by ankle position changes
                left_dy = curr_left.y - prev_left.y  # type: ignore
                right_dy = curr_right.y - prev_right.y  # type: ignore

                # A step is detected when an ankle moves down significantly
                threshold = 0.02
                if left_dy > threshold or right_dy > threshold:
                    step_frames.append(curr.frame_number)

        return step_frames

    def __enter__(self) -> "PoseTracker":
        """Context manager entry."""
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore
        """Context manager exit."""
        self.close()

    def __del__(self) -> None:
        """Destructor."""
        self.close()
