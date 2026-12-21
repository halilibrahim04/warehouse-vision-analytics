"""Lazy-OpenCV MP4 video writer abstraction for annotated analytics outputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Video writing requires OpenCV (`opencv-python-headless` or `opencv-python`). "
            "Install OpenCV or disable `--render-video`."
        ) from exc
    return cv2


class BaseVideoWriter(ABC):
    """Context-managed video sink interface."""

    @abstractmethod
    def write(self, frame_bgr: np.ndarray) -> None:
        """Append a single BGR uint8 frame to the output video."""

    @abstractmethod
    def close(self) -> None:
        """Flush and release underlying encoder resources."""

    def __enter__(self) -> BaseVideoWriter:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class OpenCVVideoWriter(BaseVideoWriter):
    """Lazily initialized OpenCV VideoWriter writing annotated MP4 clips."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        fps: float = 15.0,
        codec: str = "mp4v",
        cv2_module: Any | None = None,
    ) -> None:
        if fps <= 0.0:
            raise ValueError("fps must be positive")
        self._output_path = Path(output_path)
        self._fps = float(fps)
        self._codec = codec
        self._cv2 = cv2_module
        self._writer: Any | None = None
        self._frames_written = 0

    @property
    def output_path(self) -> Path:
        return self._output_path

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def _ensure_writer(self, width: int, height: int) -> Any:
        if self._writer is not None:
            return self._writer

        cv2 = self._cv2 if self._cv2 is not None else _import_cv2()
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*self._codec)
        writer = cv2.VideoWriter(str(self._output_path), fourcc, self._fps, (width, height))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(
                f"Failed to open video writer at '{self._output_path}' with codec '{self._codec}'"
            )
        self._writer = writer
        return self._writer

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 BGR frame, got shape {frame_bgr.shape}")
        height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        writer = self._ensure_writer(width, height)
        writer.write(frame_bgr)
        self._frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
