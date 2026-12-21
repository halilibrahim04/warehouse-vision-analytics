"""Frame source abstractions for synthetic, video file, RTSP, and image-sequence inputs."""

from warehouse_vision.io.video_source import (
    BaseFrameSource,
    ImageSequenceFrameSource,
    OpenCVFrameSource,
    SyntheticFrameSource,
    create_frame_source,
)
from warehouse_vision.io.video_writer import BaseVideoWriter, OpenCVVideoWriter

__all__ = [
    "BaseFrameSource",
    "BaseVideoWriter",
    "ImageSequenceFrameSource",
    "OpenCVFrameSource",
    "OpenCVVideoWriter",
    "SyntheticFrameSource",
    "create_frame_source",
]
