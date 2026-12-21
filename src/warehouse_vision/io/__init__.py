"""Frame source abstractions for synthetic, video file, RTSP, and image-sequence inputs."""

from warehouse_vision.io.video_source import (
    BaseFrameSource,
    ImageSequenceFrameSource,
    OpenCVFrameSource,
    SyntheticFrameSource,
    create_frame_source,
)

__all__ = [
    "BaseFrameSource",
    "ImageSequenceFrameSource",
    "OpenCVFrameSource",
    "SyntheticFrameSource",
    "create_frame_source",
]
