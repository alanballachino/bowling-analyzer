"""Pose estimation data models."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional


class PoseLandmark(IntEnum):
    """MediaPipe pose landmarks enumeration."""

    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


@dataclass
class Landmark:
    """A single pose landmark with 3D coordinates and visibility."""

    x: float  # Normalized x coordinate (0-1)
    y: float  # Normalized y coordinate (0-1)
    z: float  # Depth relative to hip midpoint
    visibility: float  # Confidence score (0-1)

    def to_pixel_coords(self, width: int, height: int) -> tuple[int, int]:
        """Convert normalized coordinates to pixel coordinates."""
        return int(self.x * width), int(self.y * height)

    @property
    def is_visible(self) -> bool:
        """Check if landmark is considered visible (visibility > 0.5)."""
        return self.visibility > 0.5


@dataclass
class PoseData:
    """Complete pose data for a single frame."""

    frame_number: int
    timestamp_ms: float
    landmarks: dict[PoseLandmark, Landmark]
    world_landmarks: Optional[dict[PoseLandmark, Landmark]] = None

    def get_landmark(self, landmark: PoseLandmark) -> Optional[Landmark]:
        """Get a specific landmark by type."""
        return self.landmarks.get(landmark)

    def get_arm_angle(self, side: str = "right") -> Optional[float]:
        """Calculate the arm angle (shoulder-elbow-wrist)."""
        import math

        if side == "right":
            shoulder = self.landmarks.get(PoseLandmark.RIGHT_SHOULDER)
            elbow = self.landmarks.get(PoseLandmark.RIGHT_ELBOW)
            wrist = self.landmarks.get(PoseLandmark.RIGHT_WRIST)
        else:
            shoulder = self.landmarks.get(PoseLandmark.LEFT_SHOULDER)
            elbow = self.landmarks.get(PoseLandmark.LEFT_ELBOW)
            wrist = self.landmarks.get(PoseLandmark.LEFT_WRIST)

        if not all([shoulder, elbow, wrist]):
            return None

        # Calculate vectors
        vec1 = (shoulder.x - elbow.x, shoulder.y - elbow.y)  # type: ignore
        vec2 = (wrist.x - elbow.x, wrist.y - elbow.y)  # type: ignore

        # Calculate angle
        dot = vec1[0] * vec2[0] + vec1[1] * vec2[1]
        mag1 = math.sqrt(vec1[0] ** 2 + vec1[1] ** 2)
        mag2 = math.sqrt(vec2[0] ** 2 + vec2[1] ** 2)

        if mag1 * mag2 == 0:
            return None

        cos_angle = dot / (mag1 * mag2)
        cos_angle = max(-1, min(1, cos_angle))  # Clamp for numerical stability
        angle = math.degrees(math.acos(cos_angle))

        return angle

    def get_knee_angle(self, side: str = "right") -> Optional[float]:
        """Calculate the knee angle (hip-knee-ankle)."""
        import math

        if side == "right":
            hip = self.landmarks.get(PoseLandmark.RIGHT_HIP)
            knee = self.landmarks.get(PoseLandmark.RIGHT_KNEE)
            ankle = self.landmarks.get(PoseLandmark.RIGHT_ANKLE)
        else:
            hip = self.landmarks.get(PoseLandmark.LEFT_HIP)
            knee = self.landmarks.get(PoseLandmark.LEFT_KNEE)
            ankle = self.landmarks.get(PoseLandmark.LEFT_ANKLE)

        if not all([hip, knee, ankle]):
            return None

        vec1 = (hip.x - knee.x, hip.y - knee.y)  # type: ignore
        vec2 = (ankle.x - knee.x, ankle.y - knee.y)  # type: ignore

        dot = vec1[0] * vec2[0] + vec1[1] * vec2[1]
        mag1 = math.sqrt(vec1[0] ** 2 + vec1[1] ** 2)
        mag2 = math.sqrt(vec2[0] ** 2 + vec2[1] ** 2)

        if mag1 * mag2 == 0:
            return None

        cos_angle = dot / (mag1 * mag2)
        cos_angle = max(-1, min(1, cos_angle))
        angle = math.degrees(math.acos(cos_angle))

        return angle

    def get_body_lean_angle(self) -> Optional[float]:
        """Calculate forward/backward lean angle of the torso."""
        import math

        left_shoulder = self.landmarks.get(PoseLandmark.LEFT_SHOULDER)
        right_shoulder = self.landmarks.get(PoseLandmark.RIGHT_SHOULDER)
        left_hip = self.landmarks.get(PoseLandmark.LEFT_HIP)
        right_hip = self.landmarks.get(PoseLandmark.RIGHT_HIP)

        if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
            return None

        # Calculate midpoints
        shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2  # type: ignore
        shoulder_mid_y = (left_shoulder.y + right_shoulder.y) / 2  # type: ignore
        hip_mid_x = (left_hip.x + right_hip.x) / 2  # type: ignore
        hip_mid_y = (left_hip.y + right_hip.y) / 2  # type: ignore

        # Calculate angle from vertical
        dx = shoulder_mid_x - hip_mid_x
        dy = shoulder_mid_y - hip_mid_y

        angle = math.degrees(math.atan2(dx, -dy))  # Negative dy because y increases downward

        return angle
