"""Deterministic mock detector driven by synthetic scenario definitions."""

from __future__ import annotations

from warehouse_vision.contracts.models import Detection, DetectorConfig, FramePacket
from warehouse_vision.detectors.base import BaseDetector
from warehouse_vision.synthetic.scenarios import SyntheticScenario


class MockDetector(BaseDetector):
    """Replays pre-defined synthetic detections filtered by config thresholds and classes."""

    def __init__(
        self,
        config: DetectorConfig,
        *,
        scenario: SyntheticScenario | None = None,
        detections_by_frame: dict[int, list[Detection]] | None = None,
    ) -> None:
        self._config = config
        self._target_classes = frozenset(config.target_classes)
        self._detections_by_frame: dict[int, list[Detection]] = {}

        if scenario is not None:
            for item in scenario.frames:
                self._detections_by_frame[item.frame_index] = list(item.detections)
        if detections_by_frame is not None:
            self._detections_by_frame.update(detections_by_frame)

    def detect(self, frame: FramePacket) -> list[Detection]:
        raw = self._detections_by_frame.get(frame.frame_index, [])
        return [
            det
            for det in raw
            if det.confidence >= self._config.confidence_threshold
            and det.class_name in self._target_classes
        ]
