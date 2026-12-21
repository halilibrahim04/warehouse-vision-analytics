"""Deterministic mock tracker driven by synthetic scenarios."""

from __future__ import annotations

from warehouse_vision.contracts.models import Detection, FramePacket, Track
from warehouse_vision.synthetic.scenarios import SyntheticScenario
from warehouse_vision.trackers.base import BaseTracker


class MockTracker(BaseTracker):
    """Replays pre-defined synthetic tracks or converts detections 1:1 when no scenario is given."""

    def __init__(
        self,
        *,
        scenario: SyntheticScenario | None = None,
        tracks_by_frame: dict[int, list[Track]] | None = None,
    ) -> None:
        self._tracks_by_frame: dict[int, list[Track]] = {}
        if scenario is not None:
            for item in scenario.frames:
                self._tracks_by_frame[item.frame_index] = list(item.tracks)
        if tracks_by_frame is not None:
            self._tracks_by_frame.update(tracks_by_frame)

    def reset(self) -> None:
        return None

    def update(self, detections: list[Detection], frame: FramePacket) -> list[Track]:
        if frame.frame_index in self._tracks_by_frame:
            return list(self._tracks_by_frame[frame.frame_index])

        return [
            Track(
                track_id=idx + 1,
                bbox_xyxy=det.bbox_xyxy,
                confidence=det.confidence,
                class_id=det.class_id,
                class_name=det.class_name,
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
            )
            for idx, det in enumerate(detections)
        ]
