"""Lazy-imported BoxMOT adapter supporting ByteTrack and BoT-SORT behind `BaseTracker`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from warehouse_vision.contracts.models import (
    Detection,
    FramePacket,
    Track,
    TrackerConfig,
    TrackerType,
)
from warehouse_vision.trackers.base import BaseTracker


@dataclass
class _TrackMeta:
    age_frames: int = 0
    hits: int = 0
    last_center: tuple[float, float] | None = None


class BoxMOTTrackerAdapter(BaseTracker):
    """Decoupled adapter around `boxmot.ByteTrack` and `boxmot.BotSort` with lazy imports.

    Heavy `[vision]` dependencies (`boxmot`, `torch`) are only imported when the tracker
    is actually initialized for inference, keeping local CPU `.venv` lightweight.
    """

    def __init__(
        self,
        config: TrackerConfig,
        *,
        class_mapping: dict[int, str],
        device: str = "cpu",
        backend_factory: Callable[[TrackerConfig, str], Any] | None = None,
    ) -> None:
        if config.tracker_type not in (TrackerType.BYTETRACK, TrackerType.BOTSORT):
            raise ValueError(
                f"BoxMOTTrackerAdapter only supports bytetrack/botsort, got {config.tracker_type}"
            )
        self._config = config
        self._class_mapping = dict(class_mapping)
        self._device = device
        self._backend_factory = backend_factory
        self._backend: Any | None = None
        self._meta: dict[int, _TrackMeta] = {}

    def _resolve_device(self) -> str:
        if self._device != "auto":
            return self._device
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _build_default_backend(self) -> Any:
        try:
            from boxmot import BotSort, ByteTrack
        except ImportError as exc:
            raise ImportError(
                f"Tracker '{self._config.tracker_type}' requires optional [vision] dependencies "
                '(`boxmot`). Install them in your GPU environment via `pip install -e ".[vision]"` '
                "or switch `tracker.tracker_type` to `iou` / `mock` for local CPU execution."
            ) from exc

        cfg = self._config
        if cfg.tracker_type == TrackerType.BYTETRACK:
            return ByteTrack(
                track_thresh=cfg.track_high_thresh,
                match_thresh=cfg.match_thresh,
                track_buffer=cfg.track_buffer,
                **cfg.extra_params,
            )

        reid_weights = Path(cfg.reid_weights) if cfg.reid_weights else Path("osnet_x0_25_msmt17.pt")
        resolved_device = self._resolve_device()
        half = resolved_device not in ("cpu", "mps")
        return BotSort(
            reid_weights=reid_weights,
            device=resolved_device,
            half=half,
            track_high_thresh=cfg.track_high_thresh,
            track_low_thresh=cfg.track_low_thresh,
            new_track_thresh=cfg.new_track_thresh,
            track_buffer=cfg.track_buffer,
            match_thresh=cfg.match_thresh,
            cmc_method=cfg.cmc_method,
            with_reid=cfg.with_reid,
            **cfg.extra_params,
        )

    def _ensure_backend(self) -> Any:
        if self._backend is None:
            if self._backend_factory is not None:
                self._backend = self._backend_factory(self._config, self._resolve_device())
            else:
                self._backend = self._build_default_backend()
        return self._backend

    def reset(self) -> None:
        self._meta.clear()
        if self._backend is not None and hasattr(self._backend, "reset"):
            self._backend.reset()
        else:
            self._backend = None

    def update(self, detections: list[Detection], frame: FramePacket) -> list[Track]:
        backend = self._ensure_backend()

        if detections:
            dets_np = np.asarray(
                [
                    [
                        det.bbox_xyxy[0],
                        det.bbox_xyxy[1],
                        det.bbox_xyxy[2],
                        det.bbox_xyxy[3],
                        det.confidence,
                        float(det.class_id),
                    ]
                    for det in detections
                ],
                dtype=np.float32,
            )
        else:
            dets_np = np.empty((0, 6), dtype=np.float32)

        if frame.image is not None:
            frame_img = frame.image
        elif self._config.with_reid:
            raise ValueError("BoT-SORT with `with_reid=True` requires `frame.image` to be set")
        else:
            frame_img = np.zeros((frame.height, frame.width, 3), dtype=np.uint8)

        raw_tracks = backend.update(dets_np, frame_img)
        if raw_tracks is None or len(raw_tracks) == 0:
            return []

        raw_arr = np.asarray(raw_tracks, dtype=np.float64)
        if raw_arr.ndim == 1:
            raw_arr = raw_arr.reshape(1, -1)

        tracks: list[Track] = []
        for row in raw_arr:
            if len(row) < 7:
                continue
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if x2 <= x1 or y2 <= y1:
                continue
            track_id = int(row[4])
            conf = float(np.clip(row[5], 0.0, 1.0))
            cls_id = int(row[6])
            class_name = self._class_mapping.get(cls_id, f"class_{cls_id}")

            meta = self._meta.setdefault(track_id, _TrackMeta())
            meta.age_frames += 1
            meta.hits += 1
            curr_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            velocity: tuple[float, float] | None = None
            if meta.last_center is not None:
                velocity = (
                    curr_center[0] - meta.last_center[0],
                    curr_center[1] - meta.last_center[1],
                )
            meta.last_center = curr_center

            tracks.append(
                Track(
                    track_id=track_id,
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=class_name,
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    age_frames=meta.age_frames,
                    hits=meta.hits,
                    time_since_update=0,
                    velocity_xy=velocity,
                    is_confirmed=True,
                )
            )

        return tracks
