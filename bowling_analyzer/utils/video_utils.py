"""Video utility functions."""

from pathlib import Path
from typing import Generator, Optional

import cv2
import numpy as np
from numpy.typing import NDArray


def get_video_info(video_path: str | Path) -> dict:
    """Get information about a video file.

    Args:
        video_path: Path to the video file.

    Returns:
        Dictionary with video metadata.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    try:
        info = {
            "path": str(video_path),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration_seconds": (
                cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
                if cap.get(cv2.CAP_PROP_FPS) > 0
                else 0
            ),
            "codec": _get_codec(cap),
        }
        return info
    finally:
        cap.release()


def _get_codec(cap: cv2.VideoCapture) -> str:
    """Extract codec from video capture."""
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
    return codec


def extract_frames(
    video_path: str | Path,
    output_dir: Optional[str | Path] = None,
    frame_interval: int = 1,
    max_frames: Optional[int] = None,
) -> Generator[NDArray[np.uint8], None, None] | list[Path]:
    """Extract frames from a video.

    Args:
        video_path: Path to video file.
        output_dir: If provided, save frames to this directory and return paths.
        frame_interval: Extract every Nth frame.
        max_frames: Maximum number of frames to extract.

    Yields:
        Frame images if output_dir is None.

    Returns:
        List of saved frame paths if output_dir is provided.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_paths = []

    try:
        frame_num = 0
        extracted = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_num % frame_interval == 0:
                if output_dir:
                    frame_path = output_dir / f"frame_{frame_num:06d}.jpg"
                    cv2.imwrite(str(frame_path), frame)
                    saved_paths.append(frame_path)
                else:
                    yield frame

                extracted += 1

                if max_frames and extracted >= max_frames:
                    break

            frame_num += 1

        if output_dir:
            return saved_paths

    finally:
        cap.release()


def resize_video(
    input_path: str | Path,
    output_path: str | Path,
    width: Optional[int] = None,
    height: Optional[int] = None,
    scale: Optional[float] = None,
) -> Path:
    """Resize a video file.

    Args:
        input_path: Path to input video.
        output_path: Path for output video.
        width: Target width (maintains aspect ratio if height not specified).
        height: Target height (maintains aspect ratio if width not specified).
        scale: Scale factor (alternative to width/height).

    Returns:
        Path to the output video.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    try:
        orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # Calculate target dimensions
        if scale:
            new_width = int(orig_width * scale)
            new_height = int(orig_height * scale)
        elif width and height:
            new_width = width
            new_height = height
        elif width:
            new_width = width
            new_height = int(orig_height * width / orig_width)
        elif height:
            new_height = height
            new_width = int(orig_width * height / orig_height)
        else:
            new_width = orig_width
            new_height = orig_height

        # Ensure even dimensions (required for some codecs)
        new_width = new_width + (new_width % 2)
        new_height = new_height + (new_height % 2)

        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (new_width, new_height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            resized = cv2.resize(frame, (new_width, new_height))
            out.write(resized)

        out.release()

    finally:
        cap.release()

    return output_path


def concatenate_videos(
    video_paths: list[str | Path],
    output_path: str | Path,
) -> Path:
    """Concatenate multiple videos into one.

    Args:
        video_paths: List of input video paths.
        output_path: Path for output video.

    Returns:
        Path to the concatenated video.
    """
    if not video_paths:
        raise ValueError("No video paths provided")

    output_path = Path(output_path)

    # Get properties from first video
    first_cap = cv2.VideoCapture(str(video_paths[0]))
    width = int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = first_cap.get(cv2.CAP_PROP_FPS)
    first_cap.release()

    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    try:
        for video_path in video_paths:
            cap = cv2.VideoCapture(str(video_path))

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Resize if needed to match first video dimensions
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                out.write(frame)

            cap.release()

    finally:
        out.release()

    return output_path
