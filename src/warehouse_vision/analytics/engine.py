"""Unified analytics engine combining ROI geometry, dwell state machine, and counting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from warehouse_vision.analytics.counting import LineCounter, LineCountSummary
from warehouse_vision.analytics.dwell import DwellStateMachine
from warehouse_vision.contracts.models import (
    DwellRecord,
    Track,
    ZoneConfig,
    ZoneEvent,
    ZoneType,
)
from warehouse_vision.geometry.roi import ROIEngine


@dataclass(frozen=True)
class FrameAnalyticsResult:
    """Outputs produced by `AnalyticsEngine.process_frame` for a single video frame."""

    frame_index: int
    timestamp_sec: float
    events: list[ZoneEvent]
    active_dwell_records: list[DwellRecord]
    zone_occupancy: dict[str, int]
    line_counts: dict[str, LineCountSummary]


class AnalyticsEngine:
    """Decoupled analytics orchestrator with zero video/ML backend dependencies."""

    def __init__(self, camera_id: str, zones: list[ZoneConfig]) -> None:
        self._camera_id = camera_id
        self._zones = [zone for zone in zones if zone.enabled]
        self._roi_engine = ROIEngine(self._zones)
        self._dwell_machine = DwellStateMachine(camera_id=camera_id, zones=self._zones)
        line_zone_ids = [
            zone.zone_id for zone in self._zones if zone.zone_type == ZoneType.COUNTING_LINE
        ]
        self._line_counter = LineCounter(camera_id=camera_id, line_zone_ids=line_zone_ids)

    @property
    def zones(self) -> list[ZoneConfig]:
        return list(self._zones)

    def reset(self) -> None:
        """Reset all stateful analytics components."""
        self._dwell_machine.reset()
        self._line_counter.reset()

    def process_frame(
        self,
        *,
        frame_index: int,
        timestamp_sec: float,
        frame_width: int,
        frame_height: int,
        tracks: list[Track],
        wall_time_utc: datetime | None = None,
    ) -> FrameAnalyticsResult:
        """Process one frame of tracked objects against all configured zones and lines."""
        now_utc = wall_time_utc or datetime.now(UTC)

        active_keys = self._dwell_machine.get_active_keys()
        zone_matches = self._roi_engine.evaluate_polygon_zones(
            tracks,
            frame_width=frame_width,
            frame_height=frame_height,
            currently_inside_keys=active_keys,
        )
        dwell_events = self._dwell_machine.update(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            zone_matches=zone_matches,
            wall_time_utc=now_utc,
        )

        compiled_zones = self._roi_engine.get_compiled_zones(frame_width, frame_height)
        compiled_lines = [z for z in compiled_zones if z.config.zone_type == ZoneType.COUNTING_LINE]
        line_events = self._line_counter.update(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            compiled_lines=compiled_lines,
            tracks=tracks,
            wall_time_utc=now_utc,
        )

        return FrameAnalyticsResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            events=[*dwell_events, *line_events],
            active_dwell_records=self._dwell_machine.get_active_records(),
            zone_occupancy=self._dwell_machine.get_zone_occupancy(),
            line_counts=self._line_counter.get_summaries(),
        )

    def flush(self, *, wall_time_utc: datetime | None = None) -> list[ZoneEvent]:
        """Finalize open dwell sessions at end of stream and return closing events."""
        return self._dwell_machine.flush(wall_time_utc=wall_time_utc)

    def get_all_dwell_records(self) -> list[DwellRecord]:
        """Return all completed and active dwell session records."""
        return self._dwell_machine.get_all_records()

    def get_line_counts(self) -> dict[str, LineCountSummary]:
        """Return cumulative line-crossing summaries."""
        return self._line_counter.get_summaries()
