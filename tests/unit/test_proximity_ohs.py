"""Unit tests for forklift/pallet_truck - pedestrian proximity OHS rule and overlay rendering."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.unit.test_overlay_and_writer import _FakeCV2
from warehouse_vision.analytics.engine import AnalyticsEngine
from warehouse_vision.analytics.proximity import ProximityMonitor, project_to_ground_plane
from warehouse_vision.config.loader import load_config
from warehouse_vision.contracts.models import (
    EventType,
    FramePacket,
    ProximityDistanceMode,
    ProximityRuleConfig,
    Track,
)
from warehouse_vision.pipeline.runner import PipelineRunner, apply_runtime_overrides
from warehouse_vision.presentation.overlay import OverlayRenderer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _track(
    track_id: int,
    cx: float,
    bottom_y: float,
    *,
    class_name: str,
    class_id: int,
    frame_index: int,
    timestamp_sec: float,
    w: float = 60.0,
    h: float = 120.0,
) -> Track:
    return Track(
        track_id=track_id,
        bbox_xyxy=(cx - w / 2.0, bottom_y - h, cx + w / 2.0, bottom_y),
        confidence=0.9,
        class_id=class_id,
        class_name=class_name,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
    )


class TestProximityOHSRule:
    def test_pixel_mode_min_duration_grace_period_and_cooldown(self) -> None:
        rule = ProximityRuleConfig(
            rule_id="prox_px",
            name="Forklift Near Miss",
            person_class="person",
            equipment_classes=["forklift", "pallet_truck"],
            distance_mode=ProximityDistanceMode.PIXEL,
            max_distance_px=120.0,
            min_duration_sec=0.3,
            grace_period_sec=0.2,
            cooldown_sec=2.0,
            event_type=EventType.PROXIMITY_WARNING,
        )
        monitor = ProximityMonitor(camera_id="cam_1", rules=[rule])
        emitted = []

        # Frames 0..5 (t=0.0..0.5): person at x=200, forklift at x=280 (80px <= 120px)
        # Frame 2 dropped -> inside grace_period_sec=0.2s -> duration preserved!
        # Warning fires at frame 3 (t=0.3 >= min_duration_sec=0.3).
        for idx in range(6):
            ts = round(idx * 0.1, 4)
            tracks = (
                []
                if idx == 2
                else [
                    _track(
                        1,
                        200.0,
                        300.0,
                        class_name="person",
                        class_id=0,
                        frame_index=idx,
                        timestamp_sec=ts,
                    ),
                    _track(
                        2,
                        280.0,
                        300.0,
                        class_name="forklift",
                        class_id=1,
                        frame_index=idx,
                        timestamp_sec=ts,
                    ),
                ]
            )
            evts, _alerts = monitor.update(
                frame_index=idx,
                timestamp_sec=ts,
                frame_width=1280,
                frame_height=720,
                tracks=tracks,
            )
            emitted.extend(evts)

        assert len(emitted) == 1
        assert emitted[0].event_type == EventType.PROXIMITY_WARNING
        assert emitted[0].frame_index == 3
        assert emitted[0].metadata["equipment_class"] == "forklift"
        assert emitted[0].metadata["distance_value"] == pytest.approx(80.0)
        assert emitted[0].metadata["distance_unit"] == "px"

        # Separate far apart (t=0.6..0.9 -> grace expires), then come close again at t=1.0..1.4
        # Still inside cooldown_sec=2.0 (since t=0.3) -> must NOT emit duplicate alert!
        for idx in range(6, 15):
            ts = round(idx * 0.1, 4)
            equip_x = 600.0 if idx < 10 else 280.0
            evts, _ = monitor.update(
                frame_index=idx,
                timestamp_sec=ts,
                frame_width=1280,
                frame_height=720,
                tracks=[
                    _track(
                        1,
                        200.0,
                        300.0,
                        class_name="person",
                        class_id=0,
                        frame_index=idx,
                        timestamp_sec=ts,
                    ),
                    _track(
                        2,
                        equip_x,
                        300.0,
                        class_name="forklift",
                        class_id=1,
                        frame_index=idx,
                        timestamp_sec=ts,
                    ),
                ],
            )
            emitted.extend(evts)
        assert len(emitted) == 1

        # After cooldown expires (t=2.5..3.0), a new sustained encounter emits a 2nd warning!
        for idx in range(25, 31):
            ts = round(idx * 0.1, 4)
            equip_x = 600.0 if idx == 25 else 280.0
            evts, _ = monitor.update(
                frame_index=idx,
                timestamp_sec=ts,
                frame_width=1280,
                frame_height=720,
                tracks=[
                    _track(
                        1,
                        200.0,
                        300.0,
                        class_name="person",
                        class_id=0,
                        frame_index=idx,
                        timestamp_sec=ts,
                    ),
                    _track(
                        2,
                        equip_x,
                        300.0,
                        class_name="forklift",
                        class_id=1,
                        frame_index=idx,
                        timestamp_sec=ts,
                    ),
                ],
            )
            emitted.extend(evts)
        assert len(emitted) == 2

    def test_homography_ground_plane_meters_mode_and_overlay(self) -> None:
        # 100 pixels == 1.0 meter on ground plane
        homography = np.diag([0.01, 0.01, 1.0])
        assert project_to_ground_plane((250.0, 300.0), homography) == pytest.approx((2.5, 3.0))

        rule = ProximityRuleConfig(
            rule_id="prox_m",
            name="PalletTruck Ground Proximity",
            distance_mode=ProximityDistanceMode.AUTO,
            max_distance_meters=2.0,
            min_duration_sec=0.0,
            event_type=EventType.FORKLIFT_NEAR_MISS,
        )
        engine = AnalyticsEngine(
            camera_id="Camera_0000",
            zones=[],
            proximity_rules=[rule],
            homography=homography,
        )

        # Far pair: 350 px -> 3.5m > 2.0m -> no alert
        res_far = engine.process_frame(
            frame_index=0,
            timestamp_sec=0.0,
            frame_width=1280,
            frame_height=720,
            tracks=[
                _track(
                    1,
                    100.0,
                    400.0,
                    class_name="person",
                    class_id=0,
                    frame_index=0,
                    timestamp_sec=0.0,
                ),
                _track(
                    2,
                    450.0,
                    400.0,
                    class_name="pallet_truck",
                    class_id=2,
                    frame_index=0,
                    timestamp_sec=0.0,
                ),
            ],
        )
        assert res_far.events == []
        assert res_far.proximity_alerts == []

        # Close pair: 150 px -> 1.5m <= 2.0m -> immediate FORKLIFT_NEAR_MISS
        tracks_close = [
            _track(
                1, 100.0, 400.0, class_name="person", class_id=0, frame_index=1, timestamp_sec=0.1
            ),
            _track(
                2,
                250.0,
                400.0,
                class_name="pallet_truck",
                class_id=2,
                frame_index=1,
                timestamp_sec=0.1,
            ),
        ]
        res_close = engine.process_frame(
            frame_index=1,
            timestamp_sec=0.1,
            frame_width=1280,
            frame_height=720,
            tracks=tracks_close,
        )
        assert len(res_close.events) == 1
        assert res_close.events[0].event_type == EventType.FORKLIFT_NEAR_MISS
        assert res_close.events[0].metadata["distance_value"] == pytest.approx(1.5)
        assert res_close.events[0].metadata["distance_unit"] == "m"
        assert len(res_close.proximity_alerts) == 1
        assert res_close.proximity_alerts[0].triggered is True

        # Verify OverlayRenderer draws red proximity line, distance pill, and banner
        fake_cv2 = _FakeCV2()
        renderer = OverlayRenderer([], cv2_module=fake_cv2)
        frame = FramePacket(
            camera_id="Camera_0000",
            frame_index=1,
            timestamp_sec=0.1,
            width=1280,
            height=720,
        )
        renderer.render(frame, tracks_close, res_close)
        assert "line" in fake_cv2.calls
        joined_text = "\n".join(fake_cv2.texts)
        assert "NEAR MISS 1.50m" in joined_text
        assert "PROXIMITY WARNING ACTIVE" in joined_text

    def test_pipeline_writes_proximity_events_to_jsonl_and_summary(self, tmp_path: Path) -> None:
        base_cfg = load_config(REPO_ROOT / "configs" / "synthetic_demo.yaml")
        rule = ProximityRuleConfig(
            rule_id="syn_forklift_prox",
            name="Synthetic Forklift Proximity",
            distance_mode=ProximityDistanceMode.PIXEL,
            max_distance_px=120.0,
            min_duration_sec=0.1,
            grace_period_sec=0.2,
            cooldown_sec=5.0,
            event_type=EventType.PROXIMITY_WARNING,
        )
        cfg = apply_runtime_overrides(
            base_cfg.model_copy(update={"proximity_rules": [rule]}),
            output_dir=tmp_path,
        )
        result = PipelineRunner(cfg).run()

        assert result.summary["proximity_rules"]["syn_forklift_prox"]["warnings_emitted"] >= 1
        assert result.summary["event_counts_by_type"].get("PROXIMITY_WARNING", 0) >= 1
        jsonl_text = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
        assert "PROXIMITY_WARNING" in jsonl_text
        summary_disk = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        assert "syn_forklift_prox" in summary_disk["proximity_rules"]
