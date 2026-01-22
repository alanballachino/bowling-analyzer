"""Visualization utilities for bowling analysis."""

from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from bowling_analyzer.config.settings import Settings, get_settings
from bowling_analyzer.models.analysis import AnalysisResult, FormAnalysis
from bowling_analyzer.models.pose import PoseData, PoseLandmark


class Visualizer:
    """Handles visualization and annotation of analysis results."""

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize visualizer.

        Args:
            settings: Application settings.
        """
        self.settings = settings or get_settings()
        self.colors = self.settings.visualization_colors

    def draw_frame_info(
        self,
        image: NDArray[np.uint8],
        frame_number: int,
        timestamp_ms: float,
    ) -> NDArray[np.uint8]:
        """Draw frame information overlay.

        Args:
            image: Input image.
            frame_number: Current frame number.
            timestamp_ms: Current timestamp.

        Returns:
            Annotated image.
        """
        image = image.copy()

        # Draw semi-transparent background
        overlay = image.copy()
        cv2.rectangle(overlay, (10, 10), (200, 60), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image)

        # Draw frame info
        text_color = self.colors.get("text", (255, 255, 255))
        cv2.putText(
            image,
            f"Frame: {frame_number}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
        )
        cv2.putText(
            image,
            f"Time: {timestamp_ms / 1000:.2f}s",
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
        )

        return image

    def draw_pose_angles(
        self,
        image: NDArray[np.uint8],
        pose_data: PoseData,
    ) -> NDArray[np.uint8]:
        """Draw angle measurements on pose.

        Args:
            image: Input image.
            pose_data: Pose data with landmarks.

        Returns:
            Annotated image.
        """
        image = image.copy()
        h, w = image.shape[:2]
        text_color = self.colors.get("text", (255, 255, 255))

        # Draw arm angle
        arm_angle = pose_data.get_arm_angle("right")
        if arm_angle:
            elbow = pose_data.landmarks.get(PoseLandmark.RIGHT_ELBOW)
            if elbow:
                point = elbow.to_pixel_coords(w, h)
                cv2.putText(
                    image,
                    f"{arm_angle:.0f}°",
                    (point[0] + 10, point[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    text_color,
                    1,
                )

        # Draw knee angle
        knee_angle = pose_data.get_knee_angle("left")
        if knee_angle:
            knee = pose_data.landmarks.get(PoseLandmark.LEFT_KNEE)
            if knee:
                point = knee.to_pixel_coords(w, h)
                cv2.putText(
                    image,
                    f"{knee_angle:.0f}°",
                    (point[0] + 10, point[1]),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    text_color,
                    1,
                )

        return image

    def draw_speed_indicator(
        self,
        image: NDArray[np.uint8],
        speed_mph: float,
        position: tuple[int, int] = (50, 100),
    ) -> NDArray[np.uint8]:
        """Draw ball speed indicator.

        Args:
            image: Input image.
            speed_mph: Ball speed in mph.
            position: Position for the indicator.

        Returns:
            Annotated image.
        """
        image = image.copy()

        # Draw background
        x, y = position
        cv2.rectangle(image, (x - 5, y - 25), (x + 120, y + 10), (0, 0, 0), -1)

        # Draw speed text
        text_color = self.colors.get("text", (255, 255, 255))
        cv2.putText(
            image,
            f"Speed: {speed_mph:.1f} mph",
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            text_color,
            1,
        )

        return image

    def draw_phase_indicator(
        self,
        image: NDArray[np.uint8],
        phase: str,
        position: tuple[int, int] = (50, 130),
    ) -> NDArray[np.uint8]:
        """Draw current bowling phase indicator.

        Args:
            image: Input image.
            phase: Current phase name.
            position: Position for the indicator.

        Returns:
            Annotated image.
        """
        image = image.copy()

        # Draw background
        x, y = position
        cv2.rectangle(image, (x - 5, y - 25), (x + 150, y + 10), (0, 0, 0), -1)

        # Draw phase text
        text_color = self.colors.get("text", (255, 255, 255))
        phase_display = phase.replace("_", " ").title()
        cv2.putText(
            image,
            f"Phase: {phase_display}",
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            text_color,
            1,
        )

        return image

    def draw_score_overlay(
        self,
        image: NDArray[np.uint8],
        form_analysis: FormAnalysis,
    ) -> NDArray[np.uint8]:
        """Draw score overlay on image.

        Args:
            image: Input image.
            form_analysis: Form analysis results.

        Returns:
            Annotated image.
        """
        image = image.copy()
        h, w = image.shape[:2]

        # Draw semi-transparent panel on right side
        panel_width = 200
        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (w - panel_width - 10, 10),
            (w - 10, 180),
            (0, 0, 0),
            -1,
        )
        cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)

        # Draw scores
        text_color = self.colors.get("text", (255, 255, 255))
        x = w - panel_width
        y = 35

        cv2.putText(
            image,
            "SCORES",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            text_color,
            2,
        )

        y += 30
        scores = [
            ("Overall", form_analysis.overall_score),
            ("Approach", form_analysis.approach_score),
            ("Timing", form_analysis.timing_score),
            ("Release", form_analysis.release_score),
            ("Follow-thru", form_analysis.follow_through_score),
        ]

        for name, score in scores:
            # Score bar background
            cv2.rectangle(image, (x, y), (x + 150, y + 15), (50, 50, 50), -1)

            # Score bar fill
            fill_width = int(150 * score / 100)
            color = self._score_color(score)
            cv2.rectangle(image, (x, y), (x + fill_width, y + 15), color, -1)

            # Score text
            cv2.putText(
                image,
                f"{name}: {score:.0f}",
                (x + 5, y + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                text_color,
                1,
            )
            y += 25

        return image

    def _score_color(self, score: float) -> tuple[int, int, int]:
        """Get color for a score value (BGR).

        Args:
            score: Score value 0-100.

        Returns:
            BGR color tuple.
        """
        if score >= 80:
            return (0, 200, 0)  # Green
        elif score >= 60:
            return (0, 200, 200)  # Yellow
        elif score >= 40:
            return (0, 165, 255)  # Orange
        else:
            return (0, 0, 200)  # Red

    def create_trajectory_visualization(
        self,
        trajectory_points: list[tuple[float, float]],
        width: int = 800,
        height: int = 400,
    ) -> NDArray[np.uint8]:
        """Create a visualization of the ball trajectory.

        Args:
            trajectory_points: List of (x, y) trajectory points.
            width: Output image width.
            height: Output image height.

        Returns:
            Trajectory visualization image.
        """
        image = np.zeros((height, width, 3), dtype=np.uint8)

        if not trajectory_points:
            return image

        # Draw lane outline
        cv2.rectangle(image, (50, 50), (width - 50, height - 50), (100, 100, 100), 2)

        # Normalize points to fit in image
        points = np.array(trajectory_points)
        min_x, min_y = points.min(axis=0)
        max_x, max_y = points.max(axis=0)

        scale_x = (width - 120) / (max_x - min_x + 1e-6)
        scale_y = (height - 120) / (max_y - min_y + 1e-6)
        scale = min(scale_x, scale_y)

        offset_x = 60
        offset_y = 60

        # Draw trajectory
        trajectory_color = self.colors.get("trajectory", (0, 165, 255))

        scaled_points = [
            (
                int((p[0] - min_x) * scale + offset_x),
                int((p[1] - min_y) * scale + offset_y),
            )
            for p in trajectory_points
        ]

        for i in range(1, len(scaled_points)):
            cv2.line(image, scaled_points[i - 1], scaled_points[i], trajectory_color, 3)

        # Draw points
        for i, point in enumerate(scaled_points):
            # Gradient color from start to end
            progress = i / len(scaled_points)
            color = (
                int(255 * (1 - progress)),
                int(165 * progress),
                255,
            )
            cv2.circle(image, point, 4, color, -1)

        # Mark start and end
        cv2.circle(image, scaled_points[0], 8, (0, 255, 0), 2)  # Start - green
        cv2.circle(image, scaled_points[-1], 8, (0, 0, 255), 2)  # End - red

        # Add labels
        text_color = self.colors.get("text", (255, 255, 255))
        cv2.putText(
            image,
            "Release",
            (scaled_points[0][0] - 30, scaled_points[0][1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
        )
        cv2.putText(
            image,
            "Pins",
            (scaled_points[-1][0] - 15, scaled_points[-1][1] + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            text_color,
            1,
        )

        return image

    def create_summary_image(
        self,
        result: AnalysisResult,
        width: int = 1200,
        height: int = 800,
    ) -> NDArray[np.uint8]:
        """Create a summary visualization image.

        Args:
            result: Analysis result.
            width: Output width.
            height: Output height.

        Returns:
            Summary visualization image.
        """
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:] = (30, 30, 30)  # Dark gray background

        text_color = self.colors.get("text", (255, 255, 255))

        # Title
        cv2.putText(
            image,
            "BOWLING SHOT ANALYSIS",
            (width // 2 - 180, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            text_color,
            2,
        )

        # Overall score (large circle)
        center = (150, 200)
        radius = 80
        score = result.form_analysis.overall_score
        color = self._score_color(score)

        cv2.circle(image, center, radius, color, 3)
        cv2.putText(
            image,
            f"{score:.0f}",
            (center[0] - 30, center[1] + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            text_color,
            3,
        )
        cv2.putText(
            image,
            "Overall",
            (center[0] - 35, center[1] + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            text_color,
            1,
        )

        # Individual scores
        y = 350
        for name, score in [
            ("Approach", result.form_analysis.approach_score),
            ("Timing", result.form_analysis.timing_score),
            ("Release", result.form_analysis.release_score),
            ("Follow-through", result.form_analysis.follow_through_score),
        ]:
            cv2.putText(image, name, (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)

            # Score bar
            bar_x = 180
            bar_width = 150
            cv2.rectangle(image, (bar_x, y - 15), (bar_x + bar_width, y + 5), (50, 50, 50), -1)

            fill_width = int(bar_width * score / 100)
            cv2.rectangle(
                image,
                (bar_x, y - 15),
                (bar_x + fill_width, y + 5),
                self._score_color(score),
                -1,
            )

            cv2.putText(
                image,
                f"{score:.0f}",
                (bar_x + bar_width + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                1,
            )
            y += 40

        # Metrics panel
        x = 400
        y = 120
        cv2.putText(image, "METRICS", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)

        y += 40
        metrics = [
            f"Step Count: {result.pose_metrics.step_count}",
            f"Timing Consistency: {result.pose_metrics.step_timing_consistency:.0%}",
            f"Knee Bend: {result.pose_metrics.average_knee_bend:.1f}°",
            f"Body Lean: {result.pose_metrics.average_body_lean:.1f}°",
            f"Balance: {result.pose_metrics.balance_score:.0%}",
        ]

        if result.ball_metrics.average_speed_mph > 0:
            metrics.extend([
                f"Ball Speed: {result.ball_metrics.average_speed_mph:.1f} mph",
                f"Entry Angle: {result.ball_metrics.entry_angle_degrees:.1f}°",
            ])

        for metric in metrics:
            cv2.putText(image, metric, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)
            y += 30

        # Trajectory visualization
        if result.ball_metrics.trajectory_points:
            traj_img = self.create_trajectory_visualization(
                result.ball_metrics.trajectory_points,
                width=350,
                height=250,
            )
            image[500:750, 400:750] = traj_img

        # Recommendations
        x = 800
        y = 120
        cv2.putText(image, "RECOMMENDATIONS", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

        y += 35
        for rec in result.form_analysis.recommendations[:5]:
            # Wrap text
            words = rec.split()
            lines = []
            current_line = ""
            for word in words:
                if len(current_line + word) < 40:
                    current_line += word + " "
                else:
                    lines.append(current_line)
                    current_line = word + " "
            if current_line:
                lines.append(current_line)

            for line in lines:
                cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1)
                y += 20
            y += 10

        return image
