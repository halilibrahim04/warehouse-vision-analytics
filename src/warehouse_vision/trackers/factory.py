"""Factory helpers for constructing configured tracker backends."""

from __future__ import annotations

from warehouse_vision.contracts.models import TrackerConfig, TrackerType
from warehouse_vision.synthetic.scenarios import SyntheticScenario
from warehouse_vision.trackers.base import BaseTracker
from warehouse_vision.trackers.boxmot_adapter import BoxMOTTrackerAdapter
from warehouse_vision.trackers.iou import IoUTracker
from warehouse_vision.trackers.mock import MockTracker


def create_tracker(
    config: TrackerConfig,
    *,
    class_mapping: dict[int, str],
    device: str = "cpu",
    det_thresh: float | None = None,
    scenario: SyntheticScenario | None = None,
) -> BaseTracker:
    """Instantiate a `BaseTracker` matching `config.tracker_type`."""
    if config.tracker_type == TrackerType.MOCK:
        return MockTracker(scenario=scenario)
    if config.tracker_type == TrackerType.IOU:
        return IoUTracker(config)
    if config.tracker_type in (TrackerType.BYTETRACK, TrackerType.BOTSORT):
        return BoxMOTTrackerAdapter(
            config,
            class_mapping=class_mapping,
            device=device,
            det_thresh=det_thresh,
        )
    raise ValueError(f"Unsupported tracker_type: {config.tracker_type}")
