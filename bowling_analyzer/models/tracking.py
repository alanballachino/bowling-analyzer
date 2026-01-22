"""Object tracking data models for ball detection."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class BoundingBox:
    """Bounding box for detected objects."""

    x1: float  # Top-left x
    y1: float  # Top-left y
    x2: float  # Bottom-right x
    y2: float  # Bottom-right y
    confidence: float = 0.0
    class_id: int = 0
    class_name: str = ""

    @property
    def width(self) -> float:
        """Get bounding box width."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Get bounding box height."""
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        """Get center point of bounding box."""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def area(self) -> float:
        """Get area of bounding box."""
        return self.width * self.height

    def iou(self, other: "BoundingBox") -> float:
        """Calculate Intersection over Union with another bounding box."""
        x1 = max(self.x1, other.x1)
        y1 = max(self.y1, other.y1)
        x2 = min(self.x2, other.x2)
        y2 = min(self.y2, other.y2)

        if x2 < x1 or y2 < y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        union = self.area + other.area - intersection

        return intersection / union if union > 0 else 0.0

    def to_xyxy(self) -> tuple[float, float, float, float]:
        """Return box as (x1, y1, x2, y2) tuple."""
        return (self.x1, self.y1, self.x2, self.y2)

    def to_xywh(self) -> tuple[float, float, float, float]:
        """Return box as (x, y, width, height) tuple."""
        return (self.x1, self.y1, self.width, self.height)

    def to_int_coords(self) -> tuple[int, int, int, int]:
        """Return integer pixel coordinates."""
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))


@dataclass
class Detection:
    """A single object detection result."""

    frame_number: int
    timestamp_ms: float
    bounding_box: BoundingBox
    track_id: Optional[int] = None

    @property
    def center(self) -> tuple[float, float]:
        """Get center of detection."""
        return self.bounding_box.center

    @property
    def confidence(self) -> float:
        """Get detection confidence."""
        return self.bounding_box.confidence


@dataclass
class Track:
    """A tracked object across multiple frames."""

    track_id: int
    detections: list[Detection] = field(default_factory=list)
    is_active: bool = True
    frames_since_update: int = 0

    def add_detection(self, detection: Detection) -> None:
        """Add a detection to this track."""
        detection.track_id = self.track_id
        self.detections.append(detection)
        self.frames_since_update = 0

    def mark_missed(self) -> None:
        """Mark that detection was missed this frame."""
        self.frames_since_update += 1

    @property
    def last_detection(self) -> Optional[Detection]:
        """Get the most recent detection."""
        return self.detections[-1] if self.detections else None

    @property
    def start_frame(self) -> Optional[int]:
        """Get the starting frame number."""
        return self.detections[0].frame_number if self.detections else None

    @property
    def end_frame(self) -> Optional[int]:
        """Get the ending frame number."""
        return self.detections[-1].frame_number if self.detections else None

    def get_trajectory(self) -> list[tuple[float, float]]:
        """Get the trajectory as a list of center points."""
        return [d.center for d in self.detections]

    def get_velocities(self, fps: float) -> list[tuple[float, float]]:
        """Calculate velocities between consecutive detections."""
        if len(self.detections) < 2:
            return []

        velocities = []
        for i in range(1, len(self.detections)):
            prev = self.detections[i - 1]
            curr = self.detections[i]

            dt = (curr.timestamp_ms - prev.timestamp_ms) / 1000.0  # Convert to seconds
            if dt > 0:
                dx = curr.center[0] - prev.center[0]
                dy = curr.center[1] - prev.center[1]
                velocities.append((dx / dt, dy / dt))

        return velocities

    def get_speeds(self, fps: float, pixels_per_foot: float = 1.0) -> list[float]:
        """Calculate speeds in feet per second."""
        velocities = self.get_velocities(fps)
        speeds = []
        for vx, vy in velocities:
            speed_pixels = np.sqrt(vx**2 + vy**2)
            speed_feet = speed_pixels / pixels_per_foot
            speeds.append(speed_feet)
        return speeds
