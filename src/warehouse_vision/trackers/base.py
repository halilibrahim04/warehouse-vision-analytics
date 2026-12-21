"""Abstract multi-object tracker interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from warehouse_vision.contracts.models import Detection, FramePacket, Track


class BaseTracker(ABC):
    """Contract that every multi-object tracker backend must satisfy."""

    @abstractmethod
    def update(self, detections: list[Detection], frame: FramePacket) -> list[Track]:
        """Associate frame detections with persistent track identities."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all internal tracking state between independent video streams."""
