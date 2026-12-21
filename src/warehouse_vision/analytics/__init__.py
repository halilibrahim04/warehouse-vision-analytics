"""Dwell-time state machine, counting, and analytics orchestration."""

from warehouse_vision.analytics.counting import LineCounter, LineCountSummary
from warehouse_vision.analytics.dwell import DwellStateMachine
from warehouse_vision.analytics.engine import AnalyticsEngine, FrameAnalyticsResult
from warehouse_vision.analytics.proximity import (
    ActiveProximityAlert,
    ProximityMonitor,
    compute_pair_distance,
    project_to_ground_plane,
)

__all__ = [
    "ActiveProximityAlert",
    "AnalyticsEngine",
    "DwellStateMachine",
    "FrameAnalyticsResult",
    "LineCountSummary",
    "LineCounter",
    "ProximityMonitor",
    "compute_pair_distance",
    "project_to_ground_plane",
]
