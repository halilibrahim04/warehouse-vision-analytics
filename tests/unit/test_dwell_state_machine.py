"""Unit tests for the grace-period-aware dwell time state machine and analytics engine."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from warehouse_vision.analytics.engine import AnalyticsEngine
from warehouse_vision.contracts.models import (
    AnchorPoint,
    CoordinateMode,
    DwellRecord,
    DwellState,
    EventType,
    ExitReason,
    Track,
    ZoneConfig,
    ZoneType,
)


def _track_at(
    track_id: int,
    cx: float,
    bottom_y: float,
    *,
    frame_index: int,
    timestamp_sec: float,
    class_name: str = "person",
    class_id: int = 0,
) -> Track:
    return Track(
        track_id=track_id,
        bbox_xyxy=(cx - 20.0, bottom_y - 80.0, cx + 20.0, bottom_y),
        confidence=0.9,
        class_id=class_id,
        class_name=class_name,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
    )


def _safety_zone(
    *,
    min_dwell_sec: float = 1.0,
    grace_period_sec: float = 0.3,
    grace_max_frames: int | None = 2,
    violation_cooldown_sec: float = 5.0,
    boundary_hysteresis_px: float = 4.0,
) -> ZoneConfig:
    return ZoneConfig(
        zone_id="safety_z1",
        name="Restricted Area",
        zone_type=ZoneType.RESTRICTED_SAFETY,
        coordinate_mode=CoordinateMode.PIXEL,
        polygon=[(100.0, 100.0), (400.0, 100.0), (400.0, 400.0), (100.0, 400.0)],
        target_classes=["person"],
        anchor_point=AnchorPoint.BOTTOM_CENTER,
        min_dwell_sec=min_dwell_sec,
        grace_period_sec=grace_period_sec,
        grace_max_frames=grace_max_frames,
        violation_cooldown_sec=violation_cooldown_sec,
        boundary_hysteresis_px=boundary_hysteresis_px,
    )


class TestDwellStateMachine:
    def test_brief_dropout_preserves_dwell_and_reaches_violation(self) -> None:
        engine = AnalyticsEngine(camera_id="cam_t", zones=[_safety_zone()])
        events = []

        # 10 FPS (dt=0.1s). Frames 0..12 inside EXCEPT frames 5 and 6 are dropped (2-frame gap).
        for frame_idx in range(13):
            ts = round(frame_idx * 0.1, 4)
            tracks = (
                []
                if frame_idx in (5, 6)
                else [_track_at(1, 250.0, 250.0, frame_index=frame_idx, timestamp_sec=ts)]
            )
            res = engine.process_frame(
                frame_index=frame_idx,
                timestamp_sec=ts,
                frame_width=640,
                frame_height=480,
                tracks=tracks,
            )
            events.extend(res.events)

        event_types = [e.event_type for e in events]
        assert event_types == [EventType.ZONE_ENTER, EventType.SAFETY_VIOLATION]
        # Violation triggers at frame 10 (t=1.0s) without resetting after the 2-frame dropout.
        violation = events[1]
        assert violation.frame_index == 10
        assert violation.dwell_sec == pytest.approx(1.0)
        assert violation.metadata["grace_recoveries"] == 1

        active = engine.get_all_dwell_records()
        assert len(active) == 1
        assert active[0].state == DwellState.ACTIVE
        assert active[0].exit_reason is None
        assert active[0].grace_recovery_count == 1
        assert active[0].total_dwell_sec == pytest.approx(1.2)
        assert active[0].active_dwell_sec == pytest.approx(0.9)

    def test_grace_expiry_closes_session_and_reentry_opens_new_record(self) -> None:
        zone = _safety_zone(
            min_dwell_sec=0.5,
            grace_period_sec=0.3,
            grace_max_frames=2,
            violation_cooldown_sec=0.5,
        )
        engine = AnalyticsEngine(camera_id="cam_t", zones=[zone])
        events = []

        # Frames 0..6 inside (t=0.0..0.6 -> ENTER + VIOLATION)
        # Frames 7..10 outside (4 missed frames > grace_max_frames=2 & > 0.3s -> EXITED at frame 9)
        # Frames 15..22 re-enters (t=1.5..2.2 -> new session s2 + second VIOLATION)
        for frame_idx in range(23):
            ts = round(frame_idx * 0.1, 4)
            cx = 250.0 if frame_idx <= 6 or frame_idx >= 15 else 40.0
            res = engine.process_frame(
                frame_index=frame_idx,
                timestamp_sec=ts,
                frame_width=640,
                frame_height=480,
                tracks=[_track_at(1, cx, 250.0, frame_index=frame_idx, timestamp_sec=ts)],
            )
            events.extend(res.events)

        events.extend(engine.flush())

        enters = [e for e in events if e.event_type == EventType.ZONE_ENTER]
        exits = [e for e in events if e.event_type == EventType.ZONE_EXIT]
        violations = [e for e in events if e.event_type == EventType.SAFETY_VIOLATION]

        assert len(enters) == 2
        assert len(exits) == 2
        assert len(violations) == 2

        records = engine.get_all_dwell_records()
        assert len(records) == 2
        assert records[0].session_id != records[1].session_id
        assert records[0].state == DwellState.EXITED
        assert records[0].exit_reason == ExitReason.NORMAL
        assert records[0].entry_frame == 0
        assert records[0].exit_frame == 6
        assert records[0].total_dwell_sec == pytest.approx(0.6)

        assert records[1].state == DwellState.EXITED
        assert records[1].exit_reason == ExitReason.END_OF_STREAM
        assert records[1].entry_frame == 15
        assert records[1].exit_frame == 22
        assert records[1].total_dwell_sec == pytest.approx(0.7)

    def test_dwell_record_rejects_exit_reason_while_active(self) -> None:
        with pytest.raises(ValidationError, match="exit_reason"):
            DwellRecord(
                session_id="s_bad",
                camera_id="cam_1",
                zone_id="z1",
                track_id=1,
                class_name="person",
                state=DwellState.ACTIVE,
                entry_frame=0,
                entry_time_sec=0.0,
                last_seen_frame=5,
                last_seen_time_sec=0.5,
                exit_reason=ExitReason.NORMAL,
                active_dwell_sec=0.5,
                total_dwell_sec=0.5,
            )

    def test_violation_cooldown_suppresses_rapid_reentry_alert_spam(self) -> None:
        zone = _safety_zone(
            min_dwell_sec=0.0,
            grace_period_sec=0.1,
            grace_max_frames=1,
            violation_cooldown_sec=5.0,
        )
        engine = AnalyticsEngine(camera_id="cam_cd", zones=[zone])
        events = []

        # Frame 0: enter -> immediate violation at t=0.0
        # Frames 1..3: outside -> session exits
        # Frame 4 (t=0.4 < cooldown 5.0): re-enter -> new session enters, violation suppressed!
        for frame_idx, inside in [(0, True), (1, False), (2, False), (3, False), (4, True)]:
            ts = round(frame_idx * 0.1, 4)
            cx = 250.0 if inside else 20.0
            res = engine.process_frame(
                frame_index=frame_idx,
                timestamp_sec=ts,
                frame_width=640,
                frame_height=480,
                tracks=[_track_at(5, cx, 250.0, frame_index=frame_idx, timestamp_sec=ts)],
            )
            events.extend(res.events)

        enters = [e for e in events if e.event_type == EventType.ZONE_ENTER]
        violations = [e for e in events if e.event_type == EventType.SAFETY_VIOLATION]
        assert len(enters) == 2
        assert len(violations) == 1

    def test_multi_object_and_multi_class_isolation(self) -> None:
        zones = [
            _safety_zone(min_dwell_sec=0.2, grace_period_sec=0.2, grace_max_frames=2),
            ZoneConfig(
                zone_id="dwell_z2",
                name="Retail Shelf",
                zone_type=ZoneType.DWELL_ZONE,
                coordinate_mode=CoordinateMode.PIXEL,
                polygon=[(450.0, 100.0), (620.0, 100.0), (620.0, 400.0), (450.0, 400.0)],
                target_classes=["person"],
                min_dwell_sec=0.3,
                grace_period_sec=0.2,
            ),
        ]
        engine = AnalyticsEngine(camera_id="cam_multi", zones=zones)
        events = []

        for frame_idx in range(6):
            ts = round(frame_idx * 0.1, 4)
            tracks = [
                # Person 1 in safety zone
                _track_at(1, 200.0, 250.0, frame_index=frame_idx, timestamp_sec=ts),
                # Person 2 in dwell zone
                _track_at(2, 520.0, 250.0, frame_index=frame_idx, timestamp_sec=ts),
                # Forklift 3 in safety zone (must be ignored by person-only filter!)
                _track_at(
                    3,
                    250.0,
                    250.0,
                    frame_index=frame_idx,
                    timestamp_sec=ts,
                    class_name="forklift",
                    class_id=1,
                ),
            ]
            res = engine.process_frame(
                frame_index=frame_idx,
                timestamp_sec=ts,
                frame_width=640,
                frame_height=480,
                tracks=tracks,
            )
            events.extend(res.events)

        track_ids_in_events = {e.track_id for e in events}
        assert track_ids_in_events == {1, 2}
        assert any(e.event_type == EventType.SAFETY_VIOLATION and e.track_id == 1 for e in events)
        assert any(
            e.event_type == EventType.DWELL_THRESHOLD_REACHED and e.track_id == 2 for e in events
        )
