"""Frame data models for video processing."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class FrameMetadata:
    """Metadata for a video frame."""

    frame_number: int
    timestamp_ms: float
    width: int
    height: int
    fps: float

    @property
    def timestamp_seconds(self) -> float:
        """Get timestamp in seconds."""
        return self.timestamp_ms / 1000.0


@dataclass
class Frame:
    """Represents a single video frame with metadata."""

    image: NDArray[np.uint8]
    metadata: FrameMetadata
    annotations: dict[str, Any] = field(default_factory=dict)

    @property
    def frame_number(self) -> int:
        """Get the frame number."""
        return self.metadata.frame_number

    @property
    def timestamp_ms(self) -> float:
        """Get the timestamp in milliseconds."""
        return self.metadata.timestamp_ms

    @property
    def shape(self) -> tuple[int, int, int]:
        """Get the frame shape (height, width, channels)."""
        return self.image.shape  # type: ignore

    def copy(self) -> "Frame":
        """Create a copy of the frame."""
        return Frame(
            image=self.image.copy(),
            metadata=self.metadata,
            annotations=self.annotations.copy(),
        )
