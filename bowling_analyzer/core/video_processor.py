"""Video processing module for ingesting and processing bowling videos."""

import logging
from pathlib import Path
from typing import Generator, Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from bowling_analyzer.config.settings import Settings, get_settings
from bowling_analyzer.models.frame import Frame, FrameMetadata

logger = logging.getLogger(__name__)


class VideoProcessorError(Exception):
    """Exception raised for video processing errors."""

    pass


class VideoProcessor:
    """Handles video ingestion, frame extraction, and preprocessing."""

    def __init__(self, settings: Optional[Settings] = None):
        """Initialize the video processor.

        Args:
            settings: Application settings. Uses defaults if not provided.
        """
        self.settings = settings or get_settings()
        self._capture: Optional[cv2.VideoCapture] = None
        self._video_path: Optional[Path] = None

    @property
    def is_open(self) -> bool:
        """Check if a video is currently open."""
        return self._capture is not None and self._capture.isOpened()

    @property
    def video_path(self) -> Optional[Path]:
        """Get the current video path."""
        return self._video_path

    def open(self, video_path: str | Path) -> dict[str, float | int | str]:
        """Open a video file for processing.

        Args:
            video_path: Path to the video file.

        Returns:
            Dictionary containing video metadata.

        Raises:
            VideoProcessorError: If video cannot be opened or is invalid.
        """
        video_path = Path(video_path)

        if not video_path.exists():
            raise VideoProcessorError(f"Video file not found: {video_path}")

        # Check file extension
        extension = video_path.suffix.lower().lstrip(".")
        if extension not in self.settings.supported_formats:
            raise VideoProcessorError(
                f"Unsupported video format: {extension}. "
                f"Supported formats: {self.settings.supported_formats}"
            )

        # Check file size
        file_size_mb = video_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.settings.max_video_size_mb:
            raise VideoProcessorError(
                f"Video file too large: {file_size_mb:.1f}MB. "
                f"Maximum allowed: {self.settings.max_video_size_mb}MB"
            )

        # Close any existing capture
        self.close()

        # Open the video
        self._capture = cv2.VideoCapture(str(video_path))

        if not self._capture.isOpened():
            raise VideoProcessorError(f"Failed to open video: {video_path}")

        self._video_path = video_path

        return self.get_metadata()

    def close(self) -> None:
        """Close the current video file."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
            self._video_path = None

    def get_metadata(self) -> dict[str, float | int | str]:
        """Get metadata for the current video.

        Returns:
            Dictionary containing video metadata.

        Raises:
            VideoProcessorError: If no video is open.
        """
        if not self.is_open:
            raise VideoProcessorError("No video is currently open")

        cap = self._capture
        assert cap is not None  # For type checker

        return {
            "path": str(self._video_path),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration_seconds": (
                cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
                if cap.get(cv2.CAP_PROP_FPS) > 0
                else 0
            ),
            "codec": self._get_codec(),
        }

    def _get_codec(self) -> str:
        """Get the video codec as a string."""
        if not self.is_open or self._capture is None:
            return "unknown"

        fourcc = int(self._capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
        return codec

    def read_frame(self, frame_number: Optional[int] = None) -> Optional[Frame]:
        """Read a single frame from the video.

        Args:
            frame_number: Specific frame to read. If None, reads the next frame.

        Returns:
            Frame object or None if no more frames.
        """
        if not self.is_open or self._capture is None:
            return None

        if frame_number is not None:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        ret, image = self._capture.read()
        if not ret:
            return None

        current_frame = int(self._capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        timestamp_ms = self._capture.get(cv2.CAP_PROP_POS_MSEC)
        fps = self._capture.get(cv2.CAP_PROP_FPS)

        metadata = FrameMetadata(
            frame_number=current_frame,
            timestamp_ms=timestamp_ms,
            width=image.shape[1],
            height=image.shape[0],
            fps=fps,
        )

        return Frame(image=image, metadata=metadata)

    def iterate_frames(
        self,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        frame_skip: Optional[int] = None,
    ) -> Generator[Frame, None, None]:
        """Iterate over frames in the video.

        Args:
            start_frame: Frame number to start from.
            end_frame: Frame number to end at (exclusive). None for all frames.
            frame_skip: Process every Nth frame. Uses settings default if None.

        Yields:
            Frame objects.
        """
        if not self.is_open or self._capture is None:
            return

        frame_skip = frame_skip or self.settings.frame_skip
        total_frames = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        end_frame = end_frame or total_frames

        self._capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_number = start_frame
        while frame_number < end_frame:
            frame = self.read_frame()
            if frame is None:
                break

            if (frame_number - start_frame) % frame_skip == 0:
                yield frame

            frame_number += 1

    def preprocess_frame(
        self,
        frame: Frame,
        resize: Optional[tuple[int, int]] = None,
        normalize: bool = False,
    ) -> Frame:
        """Preprocess a frame for analysis.

        Args:
            frame: Input frame.
            resize: Target size (width, height). Uses max_resolution if exceeds limits.
            normalize: Whether to normalize pixel values to 0-1.

        Returns:
            Preprocessed frame.
        """
        image = frame.image.copy()

        # Resize if needed
        h, w = image.shape[:2]
        max_w, max_h = self.settings.max_resolution

        if resize:
            image = cv2.resize(image, resize)
        elif w > max_w or h > max_h:
            scale = min(max_w / w, max_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h))

        # Normalize if requested
        if normalize:
            image = image.astype(np.float32) / 255.0

        # Update metadata
        new_metadata = FrameMetadata(
            frame_number=frame.metadata.frame_number,
            timestamp_ms=frame.metadata.timestamp_ms,
            width=image.shape[1],
            height=image.shape[0],
            fps=frame.metadata.fps,
        )

        return Frame(image=image, metadata=new_metadata, annotations=frame.annotations.copy())

    def extract_roi(
        self,
        frame: Frame,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> NDArray[np.uint8]:
        """Extract a region of interest from a frame.

        Args:
            frame: Input frame.
            x1, y1: Top-left corner.
            x2, y2: Bottom-right corner.

        Returns:
            Cropped image array.
        """
        h, w = frame.image.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        return frame.image[y1:y2, x1:x2].copy()

    def save_frame(self, frame: Frame, output_path: str | Path) -> None:
        """Save a frame to disk.

        Args:
            frame: Frame to save.
            output_path: Output file path.
        """
        cv2.imwrite(str(output_path), frame.image)

    def __enter__(self) -> "VideoProcessor":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore
        """Context manager exit."""
        self.close()

    def __del__(self) -> None:
        """Destructor to ensure video is closed."""
        self.close()


class VideoWriter:
    """Handles writing annotated video output."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float,
        width: int,
        height: int,
        codec: str = "mp4v",
    ):
        """Initialize the video writer.

        Args:
            output_path: Output video file path.
            fps: Frames per second.
            width: Video width.
            height: Video height.
            codec: FourCC codec code.
        """
        self.output_path = Path(output_path)
        self.fps = fps
        self.width = width
        self.height = height

        fourcc = cv2.VideoWriter.fourcc(*codec)
        self._writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            fps,
            (width, height),
        )

        if not self._writer.isOpened():
            raise VideoProcessorError(f"Failed to create video writer: {output_path}")

    def write_frame(self, frame: Frame | NDArray[np.uint8]) -> None:
        """Write a frame to the output video.

        Args:
            frame: Frame object or numpy array to write.
        """
        if isinstance(frame, Frame):
            image = frame.image
        else:
            image = frame

        # Ensure correct size
        h, w = image.shape[:2]
        if w != self.width or h != self.height:
            image = cv2.resize(image, (self.width, self.height))

        self._writer.write(image)

    def close(self) -> None:
        """Close the video writer."""
        if self._writer is not None:
            self._writer.release()

    def __enter__(self) -> "VideoWriter":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore
        """Context manager exit."""
        self.close()
