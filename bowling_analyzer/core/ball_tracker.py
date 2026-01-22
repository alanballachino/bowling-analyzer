"""Ball tracking module using YOLO for object detection with bounding boxes."""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from bowling_analyzer.config.settings import Settings, get_settings
from bowling_analyzer.models.frame import Frame
from bowling_analyzer.models.tracking import BoundingBox, Detection, Track

logger = logging.getLogger(__name__)


class BallTracker:
    """Tracks bowling ball using YOLO object detection with bounding boxes.

    This implements movement tracking similar to professional sports analysis
    software, using bounding boxes to track objects across frames.
    """

    # Sports ball class ID in COCO dataset (used by YOLO)
    SPORTS_BALL_CLASS_ID = 32

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize the ball tracker.

        Args:
            settings: Application settings. Uses defaults if not provided.
        """
        self.settings = settings or get_settings()
        self._model = None
        self._tracks: list[Track] = []
        self._next_track_id = 0
        self._detections_history: list[list[Detection]] = []

    def initialize(self) -> None:
        """Initialize the YOLO model for ball detection."""
        try:
            from ultralytics import YOLO

            model_path = self.settings.yolo_model

            # Check if model file exists locally
            if not Path(model_path).exists():
                logger.info(f"Downloading YOLO model: {model_path}")

            self._model = YOLO(model_path)
            logger.info(f"Ball tracker initialized with model: {model_path}")

        except ImportError:
            logger.warning(
                "ultralytics not installed. Using fallback color-based detection."
            )
            self._model = None
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self._model = None

    def close(self) -> None:
        """Release resources."""
        self._model = None
        self._tracks = []
        self._detections_history = []
        logger.info("Ball tracker closed")

    def process_frame(self, frame: Frame) -> list[Detection]:
        """Process a single frame for ball detection.

        Args:
            frame: Input video frame.

        Returns:
            List of ball detections in this frame.
        """
        if self._model is None:
            # Fallback to color-based detection
            return self._detect_by_color(frame)

        detections = self._detect_with_yolo(frame)

        # Update tracks with new detections
        self._update_tracks(detections, frame.frame_number, frame.timestamp_ms)

        self._detections_history.append(detections)

        return detections

    def _detect_with_yolo(self, frame: Frame) -> list[Detection]:
        """Detect balls using YOLO model.

        Args:
            frame: Input frame.

        Returns:
            List of Detection objects.
        """
        detections = []

        # Run YOLO inference
        results = self._model(frame.image, verbose=False)  # type: ignore

        for result in results:
            boxes = result.boxes

            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                # Filter for sports balls or any round object that could be a bowling ball
                # Class 32 is 'sports ball' in COCO
                if class_id == self.SPORTS_BALL_CLASS_ID:
                    if confidence >= self.settings.ball_detection_confidence:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()

                        bbox = BoundingBox(
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            confidence=confidence,
                            class_id=class_id,
                            class_name="sports_ball",
                        )

                        detection = Detection(
                            frame_number=frame.frame_number,
                            timestamp_ms=frame.timestamp_ms,
                            bounding_box=bbox,
                        )
                        detections.append(detection)

        return detections

    def _detect_by_color(self, frame: Frame) -> list[Detection]:
        """Fallback ball detection using color segmentation.

        Bowling balls are typically solid colors, so we can detect them
        by looking for circular objects with consistent color.

        Args:
            frame: Input frame.

        Returns:
            List of Detection objects.
        """
        detections = []

        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(frame.image, cv2.COLOR_BGR2HSV)

        # Blur to reduce noise
        blurred = cv2.GaussianBlur(hsv, (11, 11), 0)

        # Create mask for potential ball colors (adjust ranges as needed)
        # Bowling balls can be many colors, so we look for saturated colors
        lower_bound = np.array([0, 50, 50])
        upper_bound = np.array([180, 255, 255])
        mask = cv2.inRange(blurred, lower_bound, upper_bound)

        # Morphological operations to clean up
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter by size (bowling ball should be reasonable size)
            if 500 < area < 50000:
                # Check circularity
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)

                    if circularity > 0.6:  # Reasonably circular
                        x, y, w, h = cv2.boundingRect(contour)

                        # Check aspect ratio (should be close to 1 for a ball)
                        aspect_ratio = w / h if h > 0 else 0
                        if 0.7 < aspect_ratio < 1.3:
                            bbox = BoundingBox(
                                x1=float(x),
                                y1=float(y),
                                x2=float(x + w),
                                y2=float(y + h),
                                confidence=circularity,
                                class_id=-1,
                                class_name="detected_ball",
                            )

                            detection = Detection(
                                frame_number=frame.frame_number,
                                timestamp_ms=frame.timestamp_ms,
                                bounding_box=bbox,
                            )
                            detections.append(detection)

        return detections

    def _update_tracks(
        self,
        detections: list[Detection],
        frame_number: int,
        timestamp_ms: float,
    ) -> None:
        """Update tracks with new detections using IoU matching.

        Args:
            detections: New detections in current frame.
            frame_number: Current frame number.
            timestamp_ms: Current timestamp.
        """
        # Mark all tracks as not updated
        for track in self._tracks:
            track.mark_missed()

        # Match detections to existing tracks
        unmatched_detections = []

        for detection in detections:
            best_track = None
            best_iou = self.settings.ball_iou_threshold

            for track in self._tracks:
                if not track.is_active:
                    continue

                last_det = track.last_detection
                if last_det:
                    iou = detection.bounding_box.iou(last_det.bounding_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_track = track

            if best_track:
                best_track.add_detection(detection)
            else:
                unmatched_detections.append(detection)

        # Create new tracks for unmatched detections
        for detection in unmatched_detections:
            new_track = Track(track_id=self._next_track_id)
            new_track.add_detection(detection)
            self._tracks.append(new_track)
            self._next_track_id += 1

        # Deactivate old tracks
        for track in self._tracks:
            if track.frames_since_update > self.settings.ball_tracking_max_age:
                track.is_active = False

    def get_active_tracks(self) -> list[Track]:
        """Get currently active tracks.

        Returns:
            List of active Track objects.
        """
        return [t for t in self._tracks if t.is_active]

    def get_all_tracks(self) -> list[Track]:
        """Get all tracks (including inactive).

        Returns:
            List of all Track objects.
        """
        return self._tracks.copy()

    def get_primary_ball_track(self) -> Optional[Track]:
        """Get the primary ball track (longest active track).

        Returns:
            Primary Track or None if no tracks.
        """
        active_tracks = self.get_active_tracks()
        if not active_tracks:
            # Return the longest track overall
            if self._tracks:
                return max(self._tracks, key=lambda t: len(t.detections))
            return None

        return max(active_tracks, key=lambda t: len(t.detections))

    def draw_detections(
        self,
        frame: Frame,
        detections: Optional[list[Detection]] = None,
        draw_boxes: bool = True,
        draw_labels: bool = True,
        box_color: tuple[int, int, int] = (255, 0, 0),
        label_color: tuple[int, int, int] = (255, 255, 255),
    ) -> NDArray[np.uint8]:
        """Draw bounding box detections on a frame.

        Args:
            frame: Input frame.
            detections: Detections to draw. Uses last frame if None.
            draw_boxes: Whether to draw bounding boxes.
            draw_labels: Whether to draw labels.
            box_color: Color for bounding boxes (BGR).
            label_color: Color for labels (BGR).

        Returns:
            Annotated image.
        """
        image = frame.image.copy()

        if detections is None and self._detections_history:
            detections = self._detections_history[-1]

        if not detections:
            return image

        for detection in detections:
            bbox = detection.bounding_box
            x1, y1, x2, y2 = bbox.to_int_coords()

            if draw_boxes:
                cv2.rectangle(image, (x1, y1), (x2, y2), box_color, 2)

            if draw_labels:
                label = f"Ball {detection.confidence:.2f}"
                if detection.track_id is not None:
                    label = f"Ball #{detection.track_id} {detection.confidence:.2f}"

                # Draw label background
                (label_w, label_h), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    image,
                    (x1, y1 - label_h - 10),
                    (x1 + label_w, y1),
                    box_color,
                    -1,
                )
                cv2.putText(
                    image,
                    label,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    label_color,
                    1,
                )

        return image

    def draw_trajectory(
        self,
        frame: Frame,
        track: Optional[Track] = None,
        color: tuple[int, int, int] = (0, 165, 255),
        thickness: int = 2,
    ) -> NDArray[np.uint8]:
        """Draw ball trajectory on a frame.

        Args:
            frame: Input frame.
            track: Track to draw. Uses primary track if None.
            color: Trajectory color (BGR).
            thickness: Line thickness.

        Returns:
            Annotated image.
        """
        image = frame.image.copy()

        if track is None:
            track = self.get_primary_ball_track()

        if track is None or len(track.detections) < 2:
            return image

        # Draw trajectory line
        points = [
            (int(d.center[0]), int(d.center[1])) for d in track.detections
        ]

        for i in range(1, len(points)):
            cv2.line(image, points[i - 1], points[i], color, thickness)

        # Draw points
        for point in points:
            cv2.circle(image, point, 4, color, -1)

        return image

    def calculate_ball_speed(
        self,
        track: Optional[Track] = None,
        pixels_per_foot: float = 10.0,
    ) -> dict[str, float]:
        """Calculate ball speed metrics.

        Args:
            track: Track to analyze. Uses primary track if None.
            pixels_per_foot: Calibration factor for distance conversion.

        Returns:
            Dictionary of speed metrics.
        """
        if track is None:
            track = self.get_primary_ball_track()

        if track is None or len(track.detections) < 2:
            return {"average_speed_mph": 0.0, "max_speed_mph": 0.0}

        # Get speeds in feet per second
        fps = 30.0  # Default, should be obtained from video
        if track.detections:
            # Estimate FPS from timestamps
            if len(track.detections) >= 2:
                dt = (
                    track.detections[-1].timestamp_ms - track.detections[0].timestamp_ms
                )
                if dt > 0:
                    fps = (len(track.detections) - 1) * 1000 / dt

        speeds_fps = track.get_speeds(fps, pixels_per_foot)

        if not speeds_fps:
            return {"average_speed_mph": 0.0, "max_speed_mph": 0.0}

        # Convert feet per second to mph
        fps_to_mph = 0.681818

        avg_speed = np.mean(speeds_fps) * fps_to_mph
        max_speed = np.max(speeds_fps) * fps_to_mph

        return {
            "average_speed_mph": avg_speed,
            "max_speed_mph": max_speed,
            "release_speed_mph": speeds_fps[0] * fps_to_mph if speeds_fps else 0.0,
        }

    def clear_tracks(self) -> None:
        """Clear all tracks and history."""
        self._tracks = []
        self._detections_history = []
        self._next_track_id = 0

    def __enter__(self) -> "BallTracker":
        """Context manager entry."""
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore
        """Context manager exit."""
        self.close()

    def __del__(self) -> None:
        """Destructor."""
        self.close()
