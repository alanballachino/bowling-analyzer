"""Main bowling analyzer orchestrating all analysis components."""

import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from bowling_analyzer.config.settings import Settings, get_settings
from bowling_analyzer.core.ball_tracker import BallTracker
from bowling_analyzer.core.pose_tracker import PoseTracker
from bowling_analyzer.core.shot_analyzer import ShotAnalyzer
from bowling_analyzer.core.video_processor import VideoProcessor, VideoWriter
from bowling_analyzer.models.analysis import AnalysisResult, AnalysisStatus
from bowling_analyzer.models.frame import Frame
from bowling_analyzer.utils.visualization import Visualizer

logger = logging.getLogger(__name__)


class BowlingAnalyzer:
    """Main class for analyzing bowling videos.

    Orchestrates video processing, pose tracking, ball detection,
    and shot analysis to provide comprehensive bowling form analysis.
    """

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize the bowling analyzer.

        Args:
            settings: Application settings. Uses defaults if not provided.
        """
        self.settings = settings or get_settings()

        # Initialize components
        self.video_processor = VideoProcessor(settings=self.settings)
        self.pose_tracker = PoseTracker(settings=self.settings)
        self.ball_tracker = BallTracker(settings=self.settings)
        self.shot_analyzer = ShotAnalyzer(settings=self.settings)
        self.visualizer = Visualizer(settings=self.settings)

    def analyze_video(
        self,
        video_path: str | Path,
        save_annotated: bool = True,
        output_dir: Optional[str | Path] = None,
        progress_callback: Optional[callable] = None,
    ) -> AnalysisResult:
        """Analyze a bowling video.

        Args:
            video_path: Path to the video file.
            save_annotated: Whether to save an annotated video.
            output_dir: Directory for output files. Uses settings default if None.
            progress_callback: Optional callback function(current, total) for progress.

        Returns:
            AnalysisResult with complete analysis.
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir) if output_dir else self.settings.results_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create result object
        result = AnalysisResult(
            analysis_id=str(uuid.uuid4()),
            video_path=video_path,
            created_at=datetime.now(),
            status=AnalysisStatus.PROCESSING,
        )

        start_time = time.time()

        try:
            # Open video
            metadata = self.video_processor.open(video_path)
            result.video_fps = metadata["fps"]  # type: ignore
            result.video_resolution = (metadata["width"], metadata["height"])  # type: ignore
            result.total_frames = metadata["frame_count"]  # type: ignore
            result.video_duration_seconds = metadata["duration_seconds"]  # type: ignore

            logger.info(
                f"Processing video: {video_path.name} "
                f"({result.total_frames} frames, {result.video_duration_seconds:.1f}s)"
            )

            # Initialize trackers
            self.pose_tracker.initialize()
            self.ball_tracker.initialize()

            # Setup output video writer if needed
            writer = None
            if save_annotated:
                annotated_path = output_dir / f"{video_path.stem}_annotated.mp4"
                writer = VideoWriter(
                    annotated_path,
                    fps=metadata["fps"],  # type: ignore
                    width=metadata["width"],  # type: ignore
                    height=metadata["height"],  # type: ignore
                )
                result.annotated_video_path = annotated_path

            # Process frames
            frames_processed = 0
            for frame in self.video_processor.iterate_frames():
                # Track pose
                pose_data = self.pose_tracker.process_frame(frame)

                # Track ball
                detections = self.ball_tracker.process_frame(frame)

                # Annotate frame if saving
                if writer:
                    annotated = self._annotate_frame(frame, pose_data, detections)
                    writer.write_frame(annotated)

                frames_processed += 1

                # Progress callback
                if progress_callback and frames_processed % 10 == 0:
                    progress_callback(frames_processed, result.total_frames)

            result.frames_processed = frames_processed

            # Close video writer
            if writer:
                writer.close()

            # Perform analysis
            logger.info("Analyzing pose data...")
            pose_history = self.pose_tracker.get_pose_history()
            result.pose_metrics = self.shot_analyzer.analyze_pose_data(pose_history)

            logger.info("Analyzing ball tracking...")
            ball_track = self.ball_tracker.get_primary_ball_track()
            if ball_track:
                result.ball_metrics = self.shot_analyzer.analyze_ball_track(
                    ball_track,
                    fps=result.video_fps,
                )

            logger.info("Analyzing release...")
            result.release_metrics = self.shot_analyzer.analyze_release(
                pose_history,
                ball_track,
                result.pose_metrics.release_frame,
            )

            logger.info("Generating form analysis...")
            result.form_analysis = self.shot_analyzer.generate_form_analysis(
                result.pose_metrics,
                result.ball_metrics,
                result.release_metrics,
            )

            # Calculate processing time
            result.processing_time_seconds = time.time() - start_time
            result.status = AnalysisStatus.COMPLETED

            logger.info(
                f"Analysis completed in {result.processing_time_seconds:.1f}s. "
                f"Overall score: {result.form_analysis.overall_score:.1f}"
            )

        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            result.status = AnalysisStatus.FAILED
            result.error_message = str(e)
            result.processing_time_seconds = time.time() - start_time

        finally:
            # Cleanup
            self.video_processor.close()
            self.pose_tracker.close()
            self.ball_tracker.close()

        return result

    def analyze_frame(self, frame: Frame) -> dict:
        """Analyze a single frame.

        Args:
            frame: Input video frame.

        Returns:
            Dictionary with frame analysis results.
        """
        # Ensure trackers are initialized
        if not hasattr(self, "_initialized") or not self._initialized:
            self.pose_tracker.initialize()
            self.ball_tracker.initialize()
            self._initialized = True

        pose_data = self.pose_tracker.process_frame(frame)
        detections = self.ball_tracker.process_frame(frame)

        return {
            "frame_number": frame.frame_number,
            "timestamp_ms": frame.timestamp_ms,
            "pose_detected": pose_data is not None,
            "pose_data": pose_data,
            "ball_detections": len(detections),
            "detections": detections,
        }

    def _annotate_frame(
        self,
        frame: Frame,
        pose_data,
        detections: list,
    ):
        """Annotate a frame with pose and tracking visualization.

        Args:
            frame: Input frame.
            pose_data: Pose detection result.
            detections: Ball detection results.

        Returns:
            Annotated image.
        """
        image = frame.image.copy()

        # Draw pose
        if pose_data:
            image = self.pose_tracker.draw_pose(
                Frame(image=image, metadata=frame.metadata),
                pose_data,
            )

        # Draw ball detections
        if detections:
            image = self.ball_tracker.draw_detections(
                Frame(image=image, metadata=frame.metadata),
                detections,
            )

        # Draw trajectory
        image = self.ball_tracker.draw_trajectory(
            Frame(image=image, metadata=frame.metadata)
        )

        # Add frame info overlay
        image = self.visualizer.draw_frame_info(
            image,
            frame.frame_number,
            frame.timestamp_ms,
        )

        return image

    def get_analysis_summary(self, result: AnalysisResult) -> str:
        """Generate a text summary of the analysis.

        Args:
            result: Analysis result to summarize.

        Returns:
            Formatted summary string.
        """
        if result.status == AnalysisStatus.FAILED:
            return f"Analysis failed: {result.error_message}"

        lines = [
            "=" * 50,
            "BOWLING SHOT ANALYSIS SUMMARY",
            "=" * 50,
            "",
            f"Video: {result.video_path.name if result.video_path else 'N/A'}",
            f"Duration: {result.video_duration_seconds:.1f} seconds",
            f"Frames Processed: {result.frames_processed}/{result.total_frames}",
            f"Processing Time: {result.processing_time_seconds:.1f} seconds",
            "",
            "-" * 50,
            "SCORES",
            "-" * 50,
            f"Overall Score: {result.form_analysis.overall_score:.1f}/100",
            f"  - Approach: {result.form_analysis.approach_score:.1f}/100",
            f"  - Timing: {result.form_analysis.timing_score:.1f}/100",
            f"  - Release: {result.form_analysis.release_score:.1f}/100",
            f"  - Follow-through: {result.form_analysis.follow_through_score:.1f}/100",
            "",
        ]

        if result.ball_metrics.average_speed_mph > 0:
            lines.extend([
                "-" * 50,
                "BALL METRICS",
                "-" * 50,
                f"Average Speed: {result.ball_metrics.average_speed_mph:.1f} mph",
                f"Release Speed: {result.ball_metrics.release_speed_mph:.1f} mph",
                f"Entry Angle: {result.ball_metrics.entry_angle_degrees:.1f}°",
                "",
            ])

        lines.extend([
            "-" * 50,
            "APPROACH METRICS",
            "-" * 50,
            f"Step Count: {result.pose_metrics.step_count}",
            f"Timing Consistency: {result.pose_metrics.step_timing_consistency:.0%}",
            f"Average Knee Bend: {result.pose_metrics.average_knee_bend:.1f}°",
            f"Average Body Lean: {result.pose_metrics.average_body_lean:.1f}°",
            f"Balance Score: {result.pose_metrics.balance_score:.0%}",
            "",
        ])

        if result.form_analysis.strengths:
            lines.extend([
                "-" * 50,
                "STRENGTHS",
                "-" * 50,
            ])
            for strength in result.form_analysis.strengths:
                lines.append(f"  ✓ {strength}")
            lines.append("")

        if result.form_analysis.areas_for_improvement:
            lines.extend([
                "-" * 50,
                "AREAS FOR IMPROVEMENT",
                "-" * 50,
            ])
            for area in result.form_analysis.areas_for_improvement:
                lines.append(f"  • {area}")
            lines.append("")

        if result.form_analysis.recommendations:
            lines.extend([
                "-" * 50,
                "RECOMMENDATIONS",
                "-" * 50,
            ])
            for i, rec in enumerate(result.form_analysis.recommendations, 1):
                lines.append(f"  {i}. {rec}")
            lines.append("")

        if result.annotated_video_path:
            lines.extend([
                "-" * 50,
                f"Annotated video saved to: {result.annotated_video_path}",
            ])

        lines.append("=" * 50)

        return "\n".join(lines)

    def __enter__(self) -> "BowlingAnalyzer":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore
        """Context manager exit."""
        self.video_processor.close()
        self.pose_tracker.close()
        self.ball_tracker.close()
