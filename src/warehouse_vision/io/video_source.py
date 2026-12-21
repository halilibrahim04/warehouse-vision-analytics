"""Input frame readers for synthetic scenarios, MP4 videos, RTSP streams, and image sequences."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from warehouse_vision.contracts.models import FramePacket, SourceConfig, SourceType
from warehouse_vision.synthetic.scenarios import SyntheticScenario

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Reading video files or images requires OpenCV (`opencv-python-headless`)."
        ) from exc
    return cv2


class BaseFrameSource(ABC):
    """Context-managed iterable frame source yielding `FramePacket` objects."""

    @property
    def fps(self) -> float:
        """Estimated or configured source frame rate."""
        return 15.0

    @abstractmethod
    def __iter__(self) -> Iterator[FramePacket]:
        """Yield frames sequentially until stream end or `max_frames`."""

    def close(self) -> None:  # noqa: B027
        """Release underlying video/network resources."""

    def __enter__(self) -> BaseFrameSource:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class SyntheticFrameSource(BaseFrameSource):
    """Yields metadata-only `FramePacket`s from a deterministic `SyntheticScenario`."""

    def __init__(
        self,
        *,
        camera_id: str,
        scenario: SyntheticScenario,
        max_frames: int | None = None,
    ) -> None:
        self._camera_id = camera_id
        self._scenario = scenario
        self._max_frames = max_frames

    @property
    def fps(self) -> float:
        return float(self._scenario.fps)

    def __iter__(self) -> Iterator[FramePacket]:
        limit = (
            min(len(self._scenario.frames), self._max_frames)
            if self._max_frames is not None
            else len(self._scenario.frames)
        )
        for idx in range(limit):
            frame_data = self._scenario.frames[idx]
            yield FramePacket(
                camera_id=self._camera_id,
                frame_index=frame_data.frame_index,
                timestamp_sec=frame_data.timestamp_sec,
                width=self._scenario.width,
                height=self._scenario.height,
                image=None,
            )


class OpenCVFrameSource(BaseFrameSource):
    """Reads MP4/AVI video files or RTSP streams with reconnect support."""

    def __init__(self, *, camera_id: str, config: SourceConfig) -> None:
        self._camera_id = camera_id
        self._config = config
        self._cap: Any | None = None
        self._resolved_fps: float = float(config.fps_override or 30.0)

    @property
    def fps(self) -> float:
        return self._resolved_fps

    def _open_capture(self) -> Any:
        cv2 = _import_cv2()
        cap = cv2.VideoCapture(self._config.uri)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video source: {self._config.uri}")
        return cap

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self) -> Iterator[FramePacket]:
        cv2 = _import_cv2()
        self._cap = self._open_capture()
        native_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = self._config.fps_override or (native_fps if native_fps > 0.0 else 30.0)
        self._resolved_fps = float(fps)
        frame_index = 0
        reconnects_used = 0

        try:
            while True:
                if self._config.max_frames is not None and frame_index >= self._config.max_frames:
                    break

                ok, frame_bgr = self._cap.read()
                if not ok or frame_bgr is None:
                    if (
                        self._config.source_type == SourceType.RTSP
                        and reconnects_used < self._config.reconnect_attempts
                    ):
                        reconnects_used += 1
                        self.close()
                        if self._config.reconnect_delay_sec > 0.0:
                            time.sleep(self._config.reconnect_delay_sec)
                        self._cap = self._open_capture()
                        continue
                    break

                reconnects_used = 0
                height, width = frame_bgr.shape[:2]
                yield FramePacket(
                    camera_id=self._camera_id,
                    frame_index=frame_index,
                    timestamp_sec=round(frame_index / fps, 6),
                    width=int(width),
                    height=int(height),
                    image=frame_bgr,
                )
                frame_index += 1
        finally:
            self.close()


class ImageSequenceFrameSource(BaseFrameSource):
    """Reads sorted image frames from a directory (e.g., MOTChallenge / AI City sequences)."""

    def __init__(self, *, camera_id: str, config: SourceConfig) -> None:
        self._camera_id = camera_id
        self._config = config
        self._root = Path(config.uri)

    @property
    def fps(self) -> float:
        return float(self._config.fps_override or 30.0)

    def __iter__(self) -> Iterator[FramePacket]:
        if not self._root.is_dir():
            raise FileNotFoundError(f"Image sequence directory not found: {self._root}")

        image_paths = sorted(
            p for p in self._root.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise FileNotFoundError(f"No image frames found in directory: {self._root}")

        fps = self._config.fps_override or 30.0
        limit = (
            min(len(image_paths), self._config.max_frames)
            if self._config.max_frames is not None
            else len(image_paths)
        )

        cv2 = _import_cv2()
        for frame_index in range(limit):
            img_path = image_paths[frame_index]
            frame_bgr = cv2.imread(str(img_path))
            if frame_bgr is None:
                raise RuntimeError(f"Failed to decode image frame: {img_path}")
            height, width = frame_bgr.shape[:2]
            yield FramePacket(
                camera_id=self._camera_id,
                frame_index=frame_index,
                timestamp_sec=round(frame_index / fps, 6),
                width=int(width),
                height=int(height),
                image=frame_bgr,
            )


def create_frame_source(
    config: SourceConfig,
    *,
    camera_id: str,
    scenario: SyntheticScenario | None = None,
) -> BaseFrameSource:
    """Instantiate a `BaseFrameSource` for the configured `SourceType`."""
    if config.source_type == SourceType.SYNTHETIC:
        if scenario is None:
            raise ValueError("SyntheticFrameSource requires a resolved SyntheticScenario")
        return SyntheticFrameSource(
            camera_id=camera_id,
            scenario=scenario,
            max_frames=config.max_frames,
        )
    if config.source_type in (SourceType.VIDEO, SourceType.RTSP):
        return OpenCVFrameSource(camera_id=camera_id, config=config)
    if config.source_type == SourceType.IMAGE_SEQUENCE:
        return ImageSequenceFrameSource(camera_id=camera_id, config=config)
    raise ValueError(f"Unsupported source_type: {config.source_type}")
