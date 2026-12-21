"""Multi-object tracker interfaces, CPU IoU tracker, and lazy BoxMOT adapters."""

from warehouse_vision.trackers.base import BaseTracker
from warehouse_vision.trackers.boxmot_adapter import BoxMOTTrackerAdapter
from warehouse_vision.trackers.factory import create_tracker
from warehouse_vision.trackers.iou import IoUTracker
from warehouse_vision.trackers.mock import MockTracker

__all__ = [
    "BaseTracker",
    "BoxMOTTrackerAdapter",
    "IoUTracker",
    "MockTracker",
    "create_tracker",
]
