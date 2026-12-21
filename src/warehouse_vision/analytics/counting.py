"""Directional line-crossing counter with duplicate-crossing protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from warehouse_vision.contracts.models import EventType, Track, ZoneEvent, ZoneType
from warehouse_vision.geometry.roi import (
    CompiledZone,
    LineCrossingDirection,
    extract_anchor,
)


@dataclass
class LineCountSummary:
    """Cumulative directional counts for a single `counting_line` zone."""

    zone_id: str
    in_count: int = 0
    out_count: int = 0
    by_class_in: dict[str, int] = field(default_factory=dict)
    by_class_out: dict[str, int] = field(default_factory=dict)

    @property
    def net_count(self) -> int:
        return self.in_count - self.out_count


@dataclass
class _TrackLineState:
    last_anchor: tuple[float, float]
    last_nonzero_side: int | None
    last_frame_index: int


class LineCounter:
    """Evaluates tracks against `counting_line` zones and emits directed cross events."""

    def __init__(self, camera_id: str, line_zone_ids: list[str]) -> None:
        self._camera_id = camera_id
        self._summaries: dict[str, LineCountSummary] = {
            zone_id: LineCountSummary(zone_id=zone_id) for zone_id in line_zone_ids
        }
        self._track_states: dict[tuple[str, int], _TrackLineState] = {}
        self._event_seq: int = 0

    def reset(self) -> None:
        """Clear all accumulated line counts and per-track history."""
        for zone_id in list(self._summaries):
            self._summaries[zone_id] = LineCountSummary(zone_id=zone_id)
        self._track_states.clear()
        self._event_seq = 0

    def get_summaries(self) -> dict[str, LineCountSummary]:
        """Return a snapshot mapping `zone_id -> LineCountSummary`."""
        return dict(self._summaries)

    def update(
        self,
        *,
        frame_index: int,
        timestamp_sec: float,
        compiled_lines: list[CompiledZone],
        tracks: list[Track],
        wall_time_utc: datetime | None = None,
    ) -> list[ZoneEvent]:
        """Check track movements across all compiled counting lines."""
        now_utc = wall_time_utc or datetime.now(UTC)
        events: list[ZoneEvent] = []

        for compiled in compiled_lines:
            if compiled.config.zone_type != ZoneType.COUNTING_LINE:
                continue

            zone_id = compiled.config.zone_id
            summary = self._summaries.setdefault(zone_id, LineCountSummary(zone_id=zone_id))

            for track in tracks:
                if not compiled.matches_class(track.class_name):
                    continue

                curr_anchor = extract_anchor(track.bbox_xyxy, compiled.config.anchor_point)
                key = (zone_id, track.track_id)
                prev_state = self._track_states.get(key)

                if prev_state is None:
                    dist = compiled.signed_distance_to_line(curr_anchor)
                    side = 0 if abs(dist) <= 1e-6 else (1 if dist > 0.0 else -1)
                    self._track_states[key] = _TrackLineState(
                        last_anchor=curr_anchor,
                        last_nonzero_side=None if side == 0 else side,
                        last_frame_index=frame_index,
                    )
                    continue

                direction, updated_side = compiled.check_line_crossing(
                    prev_state.last_anchor,
                    curr_anchor,
                    last_nonzero_side=prev_state.last_nonzero_side,
                )
                prev_state.last_anchor = curr_anchor
                prev_state.last_nonzero_side = updated_side
                prev_state.last_frame_index = frame_index

                if direction is None:
                    continue

                if direction == LineCrossingDirection.IN:
                    summary.in_count += 1
                    summary.by_class_in[track.class_name] = (
                        summary.by_class_in.get(track.class_name, 0) + 1
                    )
                    event_type = EventType.LINE_CROSS_IN
                else:
                    summary.out_count += 1
                    summary.by_class_out[track.class_name] = (
                        summary.by_class_out.get(track.class_name, 0) + 1
                    )
                    event_type = EventType.LINE_CROSS_OUT

                self._event_seq += 1
                events.append(
                    ZoneEvent(
                        event_id=(
                            f"{self._camera_id}-{frame_index}-{zone_id}"
                            f"-t{track.track_id}-{event_type.value}-{self._event_seq}"
                        ),
                        event_type=event_type,
                        camera_id=self._camera_id,
                        zone_id=zone_id,
                        zone_type=ZoneType.COUNTING_LINE,
                        track_id=track.track_id,
                        class_name=track.class_name,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        wall_time_utc=now_utc,
                        dwell_sec=0.0,
                        anchor_xy=curr_anchor,
                        confidence=track.confidence,
                        metadata={
                            "direction": direction.value,
                            "in_count": summary.in_count,
                            "out_count": summary.out_count,
                            "net_count": summary.net_count,
                        },
                    )
                )

        return events
