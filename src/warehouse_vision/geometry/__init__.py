"""Polygon ROI containment, boundary hysteresis, and directed line-crossing geometry."""

from warehouse_vision.geometry.roi import (
    CompiledZone,
    LineCrossingDirection,
    ROIEngine,
    extract_anchor,
    scale_vertices,
)

__all__ = [
    "CompiledZone",
    "LineCrossingDirection",
    "ROIEngine",
    "extract_anchor",
    "scale_vertices",
]
