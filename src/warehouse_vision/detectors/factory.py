"""Factory helpers for constructing configured detector instances."""

from __future__ import annotations

from warehouse_vision.contracts.models import DetectorConfig, DetectorType
from warehouse_vision.detectors.base import BaseDetector
from warehouse_vision.detectors.mock import MockDetector
from warehouse_vision.detectors.yolo import YOLODetector
from warehouse_vision.synthetic.scenarios import SyntheticScenario


def create_detector(
    config: DetectorConfig,
    *,
    device: str | None = None,
    scenario: SyntheticScenario | None = None,
) -> BaseDetector:
    """Instantiate a `BaseDetector` matching `config.detector_type`."""
    if config.detector_type == DetectorType.MOCK:
        return MockDetector(config, scenario=scenario)
    if config.detector_type == DetectorType.YOLO:
        return YOLODetector(config, device=device)
    raise ValueError(f"Unsupported detector_type: {config.detector_type}")
