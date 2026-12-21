"""Unit tests for polygon ROI geometry, hysteresis, class filtering, and line crossing."""

from __future__ import annotations

import pytest

from warehouse_vision.analytics.counting import LineCounter
from warehouse_vision.contracts.models import (
    AnchorPoint,
    CoordinateMode,
    EventType,
    Track,
    ZoneConfig,
    ZoneType,
)
from warehouse_vision.geometry.roi import (
    LineCrossingDirection,
    ROIEngine,
    extract_anchor,
    scale_vertices,
)


def _make_track(
    track_id: int,
    bbox: tuple[float, float, float, float],
    *,
    class_name: str = "person",
    class_id: int = 0,
    frame_index: int = 0,
    timestamp_sec: float = 0.0,
) -> Track:
    return Track(
        track_id=track_id,
        bbox_xyxy=bbox,
        confidence=0.9,
        class_id=class_id,
        class_name=class_name,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
    )


class TestPolygonContainmentAndHysteresis:
    def test_normalized_and_pixel_scaling_and_anchors(self) -> None:
        scaled = scale_vertices([(0.1, 0.25), (0.5, 0.75)], CoordinateMode.NORMALIZED, 1000, 400)
        assert scaled == [(100.0, 100.0), (500.0, 300.0)]

        pixel = scale_vertices([(12.0, 34.0)], CoordinateMode.PIXEL, 1000, 400)
        assert pixel == [(12.0, 34.0)]

        bbox = (100.0, 200.0, 140.0, 300.0)
        assert extract_anchor(bbox, AnchorPoint.BOTTOM_CENTER) == (120.0, 300.0)
        assert extract_anchor(bbox, AnchorPoint.CENTER) == (120.0, 250.0)

    def test_boundary_hysteresis_prevents_edge_jitter_flapping(self) -> None:
        zone = ZoneConfig(
            zone_id="z_hyst",
            name="Hysteresis Zone",
            zone_type=ZoneType.RESTRICTED_SAFETY,
            coordinate_mode=CoordinateMode.PIXEL,
            polygon=[(100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)],
            target_classes=["person"],
            anchor_point=AnchorPoint.BOTTOM_CENTER,
            boundary_hysteresis_px=5.0,
        )
        engine = ROIEngine([zone])
        compiled = engine.get_compiled_zones(640, 480)[0]

        # Bottom-center at (97, 200) is 3 px outside the polygon left edge x=100.
        jitter_bbox = (77.0, 100.0, 117.0, 200.0)

        # Before entry, point 3 px outside MUST be treated as outside.
        inside_before, _, _ = compiled.contains_bbox(jitter_bbox, currently_inside=False)
        assert inside_before is False

        # Once inside, 3 px outside is still within 5 px hysteresis buffer -> stays inside!
        inside_with_hyst, _, _ = compiled.contains_bbox(jitter_bbox, currently_inside=True)
        assert inside_with_hyst is True

        # Moving 8 px outside (bottom-center at x=92) exceeds 5 px buffer -> exits!
        far_outside_bbox = (72.0, 100.0, 112.0, 200.0)
        inside_far, _, _ = compiled.contains_bbox(far_outside_bbox, currently_inside=True)
        assert inside_far is False

    def test_bbox_overlap_anchor_mode_respects_min_overlap_ratio(self) -> None:
        zone = ZoneConfig(
            zone_id="z_overlap",
            name="Overlap Zone",
            zone_type=ZoneType.RESTRICTED_SAFETY,
            coordinate_mode=CoordinateMode.PIXEL,
            polygon=[(100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)],
            anchor_point=AnchorPoint.BBOX_OVERLAP,
            min_overlap_ratio=0.25,
            boundary_hysteresis_px=0.0,
        )
        compiled = ROIEngine([zone]).get_compiled_zones(640, 480)[0]

        # Box 100x100 from x=10..110 overlaps polygon x=100..110 => 10% overlap (< 25%)
        low_overlap_box = (10.0, 150.0, 110.0, 250.0)
        inside, _, ratio = compiled.contains_bbox(low_overlap_box)
        assert inside is False
        assert ratio == pytest.approx(0.10)

        # Box 100x100 from x=70..170 overlaps polygon x=100..170 => 70% overlap (>= 25%)
        high_overlap_box = (70.0, 150.0, 170.0, 250.0)
        inside_hi, _, ratio_hi = compiled.contains_bbox(high_overlap_box)
        assert inside_hi is True
        assert ratio_hi == pytest.approx(0.70)

    def test_class_filtering_and_disabled_zones(self) -> None:
        person_zone = ZoneConfig(
            zone_id="z_person",
            name="Person Only",
            zone_type=ZoneType.RESTRICTED_SAFETY,
            coordinate_mode=CoordinateMode.PIXEL,
            polygon=[(0.0, 0.0), (500.0, 0.0), (500.0, 500.0), (0.0, 500.0)],
            target_classes=["person"],
        )
        disabled_zone = ZoneConfig(
            zone_id="z_off",
            name="Disabled",
            zone_type=ZoneType.DWELL_ZONE,
            coordinate_mode=CoordinateMode.PIXEL,
            polygon=[(0.0, 0.0), (500.0, 0.0), (500.0, 500.0), (0.0, 500.0)],
            target_classes=["person", "forklift"],
            enabled=False,
        )
        engine = ROIEngine([person_zone, disabled_zone])
        tracks = [
            _make_track(1, (100.0, 100.0, 140.0, 200.0), class_name="person", class_id=0),
            _make_track(2, (100.0, 100.0, 200.0, 200.0), class_name="forklift", class_id=1),
        ]
        matches = engine.evaluate_polygon_zones(tracks, 640, 480)

        assert "z_off" not in matches
        assert set(matches["z_person"].keys()) == {1}


class TestDirectedCountingLine:
    def test_crossing_in_out_and_on_line_no_double_count(self) -> None:
        line_zone = ZoneConfig(
            zone_id="gate_1",
            name="Vertical Gate",
            zone_type=ZoneType.COUNTING_LINE,
            coordinate_mode=CoordinateMode.PIXEL,
            polygon=[(200.0, 100.0), (200.0, 400.0)],
            target_classes=["person"],
            counting_direction=(1.0, 0.0),
        )
        engine = ROIEngine([line_zone])
        compiled = engine.get_compiled_zones(640, 480)[0]

        # Direct left -> right crossing is IN.
        direction, side = compiled.check_line_crossing((180.0, 250.0), (220.0, 250.0))
        assert direction == LineCrossingDirection.IN
        assert side == 1

        # Direct right -> left crossing is OUT.
        direction_out, side_out = compiled.check_line_crossing(
            (220.0, 250.0), (180.0, 250.0), last_nonzero_side=side
        )
        assert direction_out == LineCrossingDirection.OUT
        assert side_out == -1

        # Movement outside finite segment y-range (y=50 < 100) must NOT count.
        miss_dir, _ = compiled.check_line_crossing((180.0, 50.0), (220.0, 50.0))
        assert miss_dir is None

        # Landing directly ON the line at frame 1, then stepping across at frame 2 counts ONCE.
        counter = LineCounter(camera_id="cam_1", line_zone_ids=["gate_1"])
        seq_xs = [180.0, 200.0, 220.0, 230.0]
        all_events = []
        for idx, cx in enumerate(seq_xs):
            trk = _make_track(
                7,
                (cx - 10.0, 150.0, cx + 10.0, 250.0),
                frame_index=idx,
                timestamp_sec=idx * 0.1,
            )
            all_events.extend(
                counter.update(
                    frame_index=idx,
                    timestamp_sec=idx * 0.1,
                    compiled_lines=[compiled],
                    tracks=[trk],
                )
            )

        assert [e.event_type for e in all_events] == [EventType.LINE_CROSS_IN]
        summary = counter.get_summaries()["gate_1"]
        assert summary.in_count == 1
        assert summary.out_count == 0
        assert summary.net_count == 1
