"""Shapely-backed ROI polygon containment, hysteresis, and directed line-crossing utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from shapely.geometry import LineString, Point, Polygon, box

from warehouse_vision.contracts.models import (
    AnchorPoint,
    CoordinateMode,
    Track,
    ZoneConfig,
    ZoneType,
)


class LineCrossingDirection(StrEnum):
    """Result of evaluating a track segment against a directed counting line."""

    IN = "in"
    OUT = "out"


def scale_vertices(
    vertices: list[tuple[float, float]],
    coordinate_mode: CoordinateMode,
    frame_width: int,
    frame_height: int,
) -> list[tuple[float, float]]:
    """Convert normalized or pixel vertices into pixel coordinates for a given frame size."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive integers")

    if coordinate_mode == CoordinateMode.PIXEL:
        return [(float(x), float(y)) for x, y in vertices]

    return [(float(x) * frame_width, float(y) * frame_height) for x, y in vertices]


def extract_anchor(
    bbox_xyxy: tuple[float, float, float, float],
    anchor_point: AnchorPoint,
) -> tuple[float, float]:
    """Compute the representative `(x, y)` anchor point for a bounding box."""
    x1, y1, x2, y2 = bbox_xyxy
    cx = (x1 + x2) / 2.0
    if anchor_point == AnchorPoint.BOTTOM_CENTER:
        return (cx, y2)
    return (cx, (y1 + y2) / 2.0)


@dataclass(frozen=True)
class CompiledZone:
    """Resolution-specific Shapely representation of a `ZoneConfig`."""

    config: ZoneConfig
    frame_width: int
    frame_height: int
    pixel_vertices: tuple[tuple[float, float], ...]
    target_classes: frozenset[str]
    polygon: Polygon | None = None
    hysteresis_polygon: Polygon | None = None
    line: LineString | None = None
    in_direction_unit: tuple[float, float] | None = None
    line_normal_unit: tuple[float, float] | None = None

    def matches_class(self, class_name: str) -> bool:
        """Return True if `class_name` is targeted by this zone."""
        return class_name in self.target_classes

    def contains_bbox(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        *,
        currently_inside: bool = False,
    ) -> tuple[bool, tuple[float, float], float]:
        """Evaluate whether a bounding box is inside a polygon zone.

        When `currently_inside` is True and `boundary_hysteresis_px > 0`, the expanded
        hysteresis polygon is used so small boundary jitter does not trigger spurious exits.

        Returns:
            `(is_inside, anchor_xy, overlap_ratio)`
        """
        if self.polygon is None or self.hysteresis_polygon is None:
            raise ValueError(f"Zone '{self.config.zone_id}' is not a polygon zone")

        anchor_xy = extract_anchor(bbox_xyxy, self.config.anchor_point)
        active_poly = self.hysteresis_polygon if currently_inside else self.polygon

        if self.config.anchor_point == AnchorPoint.BBOX_OVERLAP:
            bbox_poly = box(*bbox_xyxy)
            bbox_area = bbox_poly.area
            if bbox_area <= 0.0:
                return (False, anchor_xy, 0.0)
            overlap_ratio = float(bbox_poly.intersection(active_poly).area / bbox_area)
            if self.config.min_overlap_ratio == 0.0:
                is_inside = overlap_ratio > 0.0
            else:
                is_inside = overlap_ratio >= self.config.min_overlap_ratio
            return (is_inside, anchor_xy, overlap_ratio)

        point = Point(anchor_xy)
        is_inside = bool(active_poly.covers(point))
        return (is_inside, anchor_xy, 1.0 if is_inside else 0.0)

    def signed_distance_to_line(self, point_xy: tuple[float, float]) -> float:
        """Return signed perpendicular distance of `point_xy` from the counting line."""
        if self.line is None or self.line_normal_unit is None:
            raise ValueError(f"Zone '{self.config.zone_id}' is not a counting_line zone")
        p1x, p1y = self.pixel_vertices[0]
        nx, ny = self.line_normal_unit
        return (point_xy[0] - p1x) * nx + (point_xy[1] - p1y) * ny

    def check_line_crossing(
        self,
        prev_xy: tuple[float, float],
        curr_xy: tuple[float, float],
        *,
        last_nonzero_side: int | None = None,
    ) -> tuple[LineCrossingDirection | None, int | None]:
        """Determine whether moving from `prev_xy` to `curr_xy` crosses the counting line.

        Uses both finite-segment intersection and signed side tracking so tracks grazing
        or stopping directly on the line are never double-counted.

        Returns:
            `(crossing_direction_or_none, updated_last_nonzero_side)`
        """
        if self.line is None or self.in_direction_unit is None or self.line_normal_unit is None:
            raise ValueError(f"Zone '{self.config.zone_id}' is not a counting_line zone")

        eps = 1e-6
        prev_dist = self.signed_distance_to_line(prev_xy)
        curr_dist = self.signed_distance_to_line(curr_xy)

        prev_side = 0 if abs(prev_dist) <= eps else (1 if prev_dist > 0.0 else -1)
        curr_side = 0 if abs(curr_dist) <= eps else (1 if curr_dist > 0.0 else -1)

        effective_prev_side = prev_side if prev_side != 0 else last_nonzero_side
        updated_side = curr_side if curr_side != 0 else effective_prev_side

        if prev_xy == curr_xy:
            return (None, updated_side)

        if effective_prev_side is None or curr_side == 0 or curr_side == effective_prev_side:
            return (None, updated_side)

        movement = LineString([prev_xy, curr_xy])
        if not movement.intersects(self.line):
            return (None, updated_side)

        # Positive normal points toward `in_direction_unit` (guaranteed during compilation).
        direction = (
            LineCrossingDirection.IN
            if curr_side > effective_prev_side
            else LineCrossingDirection.OUT
        )
        return (direction, updated_side)


def _compile_zone(zone: ZoneConfig, frame_width: int, frame_height: int) -> CompiledZone:
    pixel_pts = scale_vertices(zone.polygon, zone.coordinate_mode, frame_width, frame_height)
    target_classes = frozenset(zone.target_classes)

    if zone.zone_type == ZoneType.COUNTING_LINE:
        (x1, y1), (x2, y2) = pixel_pts
        line = LineString([(x1, y1), (x2, y2)])
        dx = x2 - x1
        dy = y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len <= 1e-9:
            raise ValueError(
                f"Counting line '{zone.zone_id}' has zero length at {frame_width}x{frame_height}"
            )
        # Default unit normal: 90-degree rotation of segment direction.
        nx, ny = -dy / seg_len, dx / seg_len
        if zone.counting_direction is not None:
            cdx, cdy = zone.counting_direction
            cnorm = math.hypot(cdx, cdy)
            in_unit = (cdx / cnorm, cdy / cnorm)
            # Align the line normal so positive signed distance corresponds to IN.
            if (nx * in_unit[0] + ny * in_unit[1]) < 0.0:
                nx, ny = -nx, -ny
        else:
            in_unit = (nx, ny)

        return CompiledZone(
            config=zone,
            frame_width=frame_width,
            frame_height=frame_height,
            pixel_vertices=tuple(pixel_pts),
            target_classes=target_classes,
            line=line,
            in_direction_unit=in_unit,
            line_normal_unit=(nx, ny),
        )

    poly = Polygon(pixel_pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 0.0:
        raise ValueError(
            f"Polygon zone '{zone.zone_id}' has zero area at {frame_width}x{frame_height}"
        )

    hysteresis_poly = (
        poly.buffer(zone.boundary_hysteresis_px) if zone.boundary_hysteresis_px > 0.0 else poly
    )
    return CompiledZone(
        config=zone,
        frame_width=frame_width,
        frame_height=frame_height,
        pixel_vertices=tuple(pixel_pts),
        target_classes=target_classes,
        polygon=poly,
        hysteresis_polygon=hysteresis_poly,
    )


class ROIEngine:
    """Manages compiled ROI polygons and counting lines across frame resolutions."""

    def __init__(self, zones: list[ZoneConfig]) -> None:
        self._zone_configs: list[ZoneConfig] = [zone for zone in zones if zone.enabled]
        self._cache: dict[tuple[int, int], list[CompiledZone]] = {}

    @property
    def zone_configs(self) -> list[ZoneConfig]:
        return list(self._zone_configs)

    def get_compiled_zones(self, frame_width: int, frame_height: int) -> list[CompiledZone]:
        """Return compiled zone geometries for `(frame_width, frame_height)`, caching results."""
        key = (frame_width, frame_height)
        if key not in self._cache:
            self._cache[key] = [
                _compile_zone(zone, frame_width, frame_height) for zone in self._zone_configs
            ]
        return self._cache[key]

    def evaluate_polygon_zones(
        self,
        tracks: list[Track],
        frame_width: int,
        frame_height: int,
        *,
        currently_inside_keys: set[tuple[str, int]] | None = None,
    ) -> dict[str, dict[int, tuple[Track, tuple[float, float], float]]]:
        """Evaluate all enabled polygon zones against the given tracks.

        Returns:
            Mapping `zone_id -> {track_id: (track, anchor_xy, overlap_ratio)}` for tracks
            currently inside each polygon zone and matching its `target_classes`.
        """
        inside_lookup = currently_inside_keys or set()
        results: dict[str, dict[int, tuple[Track, tuple[float, float], float]]] = {}

        for compiled in self.get_compiled_zones(frame_width, frame_height):
            if compiled.config.zone_type == ZoneType.COUNTING_LINE:
                continue

            zone_id = compiled.config.zone_id
            matched_tracks: dict[int, tuple[Track, tuple[float, float], float]] = {}
            for track in tracks:
                if not compiled.matches_class(track.class_name):
                    continue
                was_inside = (zone_id, track.track_id) in inside_lookup
                is_inside, anchor_xy, overlap = compiled.contains_bbox(
                    track.bbox_xyxy,
                    currently_inside=was_inside,
                )
                if is_inside:
                    matched_tracks[track.track_id] = (track, anchor_xy, overlap)
            results[zone_id] = matched_tracks

        return results
