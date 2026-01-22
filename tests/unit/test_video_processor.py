"""Tests for video processor module."""

from pathlib import Path

import numpy as np
import pytest

from bowling_analyzer.core.video_processor import (
    VideoProcessor,
    VideoProcessorError,
    VideoWriter,
)


class TestVideoProcessor:
    """Tests for VideoProcessor."""

    def test_open_video(self, sample_video_path, settings):
        """Test opening a video file."""
        processor = VideoProcessor(settings=settings)

        metadata = processor.open(sample_video_path)

        assert processor.is_open
        assert metadata["width"] == 640
        assert metadata["height"] == 480
        assert metadata["fps"] == 30.0
        assert metadata["frame_count"] == 30

        processor.close()
        assert not processor.is_open

    def test_open_nonexistent_video(self, settings):
        """Test opening a nonexistent video."""
        processor = VideoProcessor(settings=settings)

        with pytest.raises(VideoProcessorError, match="not found"):
            processor.open("/nonexistent/video.mp4")

    def test_read_frame(self, sample_video_path, settings):
        """Test reading a frame."""
        processor = VideoProcessor(settings=settings)
        processor.open(sample_video_path)

        frame = processor.read_frame()

        assert frame is not None
        assert frame.frame_number == 0
        assert frame.shape == (480, 640, 3)

        processor.close()

    def test_read_specific_frame(self, sample_video_path, settings):
        """Test reading a specific frame number."""
        processor = VideoProcessor(settings=settings)
        processor.open(sample_video_path)

        frame = processor.read_frame(frame_number=15)

        assert frame is not None
        assert frame.frame_number == 15

        processor.close()

    def test_iterate_frames(self, sample_video_path, settings):
        """Test iterating over frames."""
        processor = VideoProcessor(settings=settings)
        processor.open(sample_video_path)

        frames = list(processor.iterate_frames())

        assert len(frames) == 30  # All frames

        processor.close()

    def test_iterate_frames_with_skip(self, sample_video_path, settings):
        """Test iterating with frame skipping."""
        processor = VideoProcessor(settings=settings)
        processor.open(sample_video_path)

        frames = list(processor.iterate_frames(frame_skip=5))

        assert len(frames) == 6  # Every 5th frame

        processor.close()

    def test_preprocess_frame(self, sample_video_path, settings, sample_frame):
        """Test frame preprocessing."""
        processor = VideoProcessor(settings=settings)

        # Test resize
        processed = processor.preprocess_frame(sample_frame, resize=(320, 240))
        assert processed.shape == (240, 320, 3)

        # Test normalize
        processed = processor.preprocess_frame(sample_frame, normalize=True)
        assert processed.image.dtype == np.float32
        assert processed.image.max() <= 1.0

    def test_context_manager(self, sample_video_path, settings):
        """Test using processor as context manager."""
        with VideoProcessor(settings=settings) as processor:
            processor.open(sample_video_path)
            assert processor.is_open

        # Should be closed after exiting context
        assert not processor.is_open


class TestVideoWriter:
    """Tests for VideoWriter."""

    def test_write_video(self, temp_dir, sample_frame):
        """Test writing video frames."""
        output_path = temp_dir / "output.mp4"

        with VideoWriter(output_path, fps=30, width=640, height=480) as writer:
            for _ in range(10):
                writer.write_frame(sample_frame)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_write_numpy_array(self, temp_dir):
        """Test writing numpy arrays directly."""
        output_path = temp_dir / "output.mp4"

        with VideoWriter(output_path, fps=30, width=640, height=480) as writer:
            for _ in range(10):
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                writer.write_frame(frame)

        assert output_path.exists()
