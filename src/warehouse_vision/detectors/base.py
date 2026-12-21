"""Abstract object detector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from warehouse_vision.contracts.models import Detection, FramePacket


class BaseDetector(ABC):
    """Contract that every object detector backend must satisfy."""

    @abstractmethod
    def detect(self, frame: FramePacket) -> list[Detection]:
        """Run detection on a single frame packet and return filtered `Detection` objects."""

    def reset(self) -> None:  # noqa: B027
        """Reset any internal detector state between independent video streams."""
