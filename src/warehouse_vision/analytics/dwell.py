"""Grace-period-aware per-track, per-zone dwell time state machine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from warehouse_vision.contracts.models import (
    DwellRecord,
    DwellState,
    EventType,
    ExitReason,
    Track,
    ZoneConfig,
    ZoneEvent,
    ZoneType,
)

_TIME_EPS = 1e-9


@dataclass
class _ActiveDwellSession:
    """Mutable internal state for an in-progress dwell session."""

    session_id: str
    camera_id: str
    zone_id: str
    zone_type: ZoneType
    track_id: int
    class_name: str
    state: DwellState
    entry_frame: int
    entry_time_sec: float
    last_seen_frame: int
    last_seen_time_sec: float
    last_anchor_xy: tuple[float, float]
    last_confidence: float
    active_dwell_sec: float = 0.0
    grace_missed_frames: int = 0
    grace_recovery_count: int = 0
    violation_triggered: bool = False
    violation_time_sec: float | None = None

    @property
    def total_dwell_sec(self) -> float:
        return max(0.0, self.last_seen_time_sec - self.entry_time_sec)

    def to_record(
        self,
        *,
        state_override: DwellState | None = None,
        exit_frame: int | None = None,
        exit_time_sec: float | None = None,
        exit_reason: ExitReason | None = None,
    ) -> DwellRecord:
        effective_state = state_override or self.state
        return DwellRecord(
            session_id=self.session_id,
            camera_id=self.camera_id,
            zone_id=self.zone_id,
            track_id=self.track_id,
            class_name=self.class_name,
            state=effective_state,
            entry_frame=self.entry_frame,
            entry_time_sec=self.entry_time_sec,
            last_seen_frame=self.last_seen_frame,
            last_seen_time_sec=self.last_seen_time_sec,
            exit_frame=exit_frame,
            exit_time_sec=exit_time_sec,
            exit_reason=exit_reason,
            active_dwell_sec=round(self.active_dwell_sec, 6),
            total_dwell_sec=round(self.total_dwell_sec, 6),
            grace_recovery_count=self.grace_recovery_count,
            violation_triggered=self.violation_triggered,
            violation_time_sec=self.violation_time_sec,
        )


class DwellStateMachine:
    """Tracks per-`(zone_id, track_id)` dwell sessions with occlusion grace period.

    Transitions:
        ABSENT -> ACTIVE (emits ZONE_ENTER)
        ACTIVE -> ACTIVE (updates dwell, emits SAFETY_VIOLATION / DWELL_THRESHOLD_REACHED)
        ACTIVE -> GRACE  (pauses exit on brief dropout without resetting dwell timer)
        GRACE  -> ACTIVE (recovers unbroken session if track returns within grace window)
        GRACE  -> EXITED (finalizes session and emits ZONE_EXIT when grace expires)
    """

    def __init__(self, camera_id: str, zones: list[ZoneConfig]) -> None:
        self._camera_id = camera_id
        self._zones: dict[str, ZoneConfig] = {
            zone.zone_id: zone
            for zone in zones
            if zone.enabled and zone.zone_type != ZoneType.COUNTING_LINE
        }
        self._active_sessions: dict[tuple[str, int], _ActiveDwellSession] = {}
        self._completed_records: list[DwellRecord] = []
        self._session_counters: dict[tuple[str, int], int] = {}
        self._last_violation_time: dict[tuple[str, int], float] = {}
        self._event_seq: int = 0

    def reset(self) -> None:
        """Clear all active and historical dwell state."""
        self._active_sessions.clear()
        self._completed_records.clear()
        self._session_counters.clear()
        self._last_violation_time.clear()
        self._event_seq = 0

    def get_active_keys(self) -> set[tuple[str, int]]:
        """Return `(zone_id, track_id)` keys currently in `ACTIVE` state for hysteresis."""
        return {
            key
            for key, session in self._active_sessions.items()
            if session.state == DwellState.ACTIVE
        }

    def get_active_records(self) -> list[DwellRecord]:
        """Return immutable snapshots of all currently open (`ACTIVE` or `GRACE`) sessions."""
        return [session.to_record() for session in self._active_sessions.values()]

    def get_completed_records(self) -> list[DwellRecord]:
        """Return all finalized (`EXITED`) dwell session records."""
        return list(self._completed_records)

    def get_all_records(self) -> list[DwellRecord]:
        """Return all completed records followed by current active/grace snapshots."""
        return [*self._completed_records, *self.get_active_records()]

    def get_zone_occupancy(self) -> dict[str, int]:
        """Return active/grace track counts per configured polygon zone."""
        counts: dict[str, int] = {zone_id: 0 for zone_id in self._zones}
        for (zone_id, _track_id), session in self._active_sessions.items():
            if session.state in (DwellState.ACTIVE, DwellState.GRACE):
                counts[zone_id] = counts.get(zone_id, 0) + 1
        return counts

    def _next_event_id(
        self,
        zone_id: str,
        track_id: int,
        frame_index: int,
        event_type: EventType,
    ) -> str:
        self._event_seq += 1
        return (
            f"{self._camera_id}-{frame_index}-{zone_id}"
            f"-t{track_id}-{event_type.value}-{self._event_seq}"
        )

    def _is_grace_expired(
        self,
        session: _ActiveDwellSession,
        zone: ZoneConfig,
        timestamp_sec: float,
    ) -> bool:
        elapsed_since_seen = timestamp_sec - session.last_seen_time_sec
        if elapsed_since_seen > zone.grace_period_sec + _TIME_EPS:
            return True
        return (
            zone.grace_max_frames is not None
            and session.grace_missed_frames > zone.grace_max_frames
        )

    def _finalize_session(
        self,
        key: tuple[str, int],
        *,
        wall_time_utc: datetime,
        exit_reason: ExitReason,
        trigger: str,
    ) -> ZoneEvent:
        session = self._active_sessions.pop(key)
        record = session.to_record(
            state_override=DwellState.EXITED,
            exit_frame=session.last_seen_frame,
            exit_time_sec=session.last_seen_time_sec,
            exit_reason=exit_reason,
        )
        self._completed_records.append(record)
        return ZoneEvent(
            event_id=self._next_event_id(
                session.zone_id,
                session.track_id,
                session.last_seen_frame,
                EventType.ZONE_EXIT,
            ),
            event_type=EventType.ZONE_EXIT,
            camera_id=self._camera_id,
            zone_id=session.zone_id,
            zone_type=session.zone_type,
            track_id=session.track_id,
            class_name=session.class_name,
            frame_index=session.last_seen_frame,
            timestamp_sec=session.last_seen_time_sec,
            wall_time_utc=wall_time_utc,
            dwell_sec=record.total_dwell_sec,
            anchor_xy=session.last_anchor_xy,
            confidence=session.last_confidence,
            metadata={
                "session_id": session.session_id,
                "active_dwell_sec": record.active_dwell_sec,
                "grace_recoveries": session.grace_recovery_count,
                "exit_reason": exit_reason.value,
                "reason": trigger,
            },
        )

    def _maybe_emit_threshold_event(
        self,
        session: _ActiveDwellSession,
        zone: ZoneConfig,
        *,
        frame_index: int,
        timestamp_sec: float,
        wall_time_utc: datetime,
        anchor_xy: tuple[float, float],
        confidence: float,
    ) -> ZoneEvent | None:
        if session.violation_triggered:
            return None
        if zone.zone_type not in (ZoneType.RESTRICTED_SAFETY, ZoneType.DWELL_ZONE):
            return None

        total_dwell = session.total_dwell_sec
        if total_dwell + _TIME_EPS < zone.min_dwell_sec:
            return None

        key = (zone.zone_id, session.track_id)
        if zone.zone_type == ZoneType.RESTRICTED_SAFETY:
            last_emit = self._last_violation_time.get(key)
            if (
                last_emit is not None
                and zone.violation_cooldown_sec > 0.0
                and (timestamp_sec - last_emit) + _TIME_EPS < zone.violation_cooldown_sec
            ):
                return None
            event_type = EventType.SAFETY_VIOLATION
            self._last_violation_time[key] = timestamp_sec
        else:
            event_type = EventType.DWELL_THRESHOLD_REACHED

        session.violation_triggered = True
        session.violation_time_sec = timestamp_sec
        return ZoneEvent(
            event_id=self._next_event_id(zone.zone_id, session.track_id, frame_index, event_type),
            event_type=event_type,
            camera_id=self._camera_id,
            zone_id=zone.zone_id,
            zone_type=zone.zone_type,
            track_id=session.track_id,
            class_name=session.class_name,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            wall_time_utc=wall_time_utc,
            dwell_sec=round(total_dwell, 6),
            anchor_xy=anchor_xy,
            confidence=confidence,
            metadata={
                "session_id": session.session_id,
                "min_dwell_sec": zone.min_dwell_sec,
                "active_dwell_sec": round(session.active_dwell_sec, 6),
                "grace_recoveries": session.grace_recovery_count,
            },
        )

    def _start_new_session(
        self,
        zone: ZoneConfig,
        track: Track,
        anchor_xy: tuple[float, float],
        *,
        frame_index: int,
        timestamp_sec: float,
        wall_time_utc: datetime,
    ) -> list[ZoneEvent]:
        key = (zone.zone_id, track.track_id)
        seq = self._session_counters.get(key, 0) + 1
        self._session_counters[key] = seq
        session_id = f"{self._camera_id}-{zone.zone_id}-t{track.track_id}-s{seq}"

        session = _ActiveDwellSession(
            session_id=session_id,
            camera_id=self._camera_id,
            zone_id=zone.zone_id,
            zone_type=zone.zone_type,
            track_id=track.track_id,
            class_name=track.class_name,
            state=DwellState.ACTIVE,
            entry_frame=frame_index,
            entry_time_sec=timestamp_sec,
            last_seen_frame=frame_index,
            last_seen_time_sec=timestamp_sec,
            last_anchor_xy=anchor_xy,
            last_confidence=track.confidence,
        )
        self._active_sessions[key] = session

        emitted: list[ZoneEvent] = [
            ZoneEvent(
                event_id=self._next_event_id(
                    zone.zone_id, track.track_id, frame_index, EventType.ZONE_ENTER
                ),
                event_type=EventType.ZONE_ENTER,
                camera_id=self._camera_id,
                zone_id=zone.zone_id,
                zone_type=zone.zone_type,
                track_id=track.track_id,
                class_name=track.class_name,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                wall_time_utc=wall_time_utc,
                dwell_sec=0.0,
                anchor_xy=anchor_xy,
                confidence=track.confidence,
                metadata={"session_id": session_id},
            )
        ]

        threshold_event = self._maybe_emit_threshold_event(
            session,
            zone,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            wall_time_utc=wall_time_utc,
            anchor_xy=anchor_xy,
            confidence=track.confidence,
        )
        if threshold_event is not None:
            emitted.append(threshold_event)

        return emitted

    def update(
        self,
        *,
        frame_index: int,
        timestamp_sec: float,
        zone_matches: dict[str, dict[int, tuple[Track, tuple[float, float], float]]],
        wall_time_utc: datetime | None = None,
    ) -> list[ZoneEvent]:
        """Advance the dwell state machine for one frame and return emitted domain events."""
        now_utc = wall_time_utc or datetime.now(UTC)
        events: list[ZoneEvent] = []

        present_keys: set[tuple[str, int]] = set()
        for zone_id, matched_tracks in zone_matches.items():
            zone = self._zones.get(zone_id)
            if zone is None:
                continue

            for track_id, (track, anchor_xy, _overlap) in matched_tracks.items():
                key = (zone_id, track_id)
                present_keys.add(key)
                session = self._active_sessions.get(key)

                if session is None:
                    events.extend(
                        self._start_new_session(
                            zone,
                            track,
                            anchor_xy,
                            frame_index=frame_index,
                            timestamp_sec=timestamp_sec,
                            wall_time_utc=now_utc,
                        )
                    )
                    continue

                if session.state == DwellState.GRACE:
                    if self._is_grace_expired(session, zone, timestamp_sec):
                        events.append(
                            self._finalize_session(
                                key,
                                wall_time_utc=now_utc,
                                exit_reason=ExitReason.NORMAL,
                                trigger="grace_expired",
                            )
                        )
                        events.extend(
                            self._start_new_session(
                                zone,
                                track,
                                anchor_xy,
                                frame_index=frame_index,
                                timestamp_sec=timestamp_sec,
                                wall_time_utc=now_utc,
                            )
                        )
                        continue

                    # Successful recovery within grace window: preserve entry_time_sec & dwell.
                    session.state = DwellState.ACTIVE
                    session.grace_missed_frames = 0
                    session.grace_recovery_count += 1
                else:
                    dt = max(0.0, timestamp_sec - session.last_seen_time_sec)
                    session.active_dwell_sec += dt

                session.last_seen_frame = frame_index
                session.last_seen_time_sec = timestamp_sec
                session.last_anchor_xy = anchor_xy
                session.last_confidence = track.confidence

                threshold_event = self._maybe_emit_threshold_event(
                    session,
                    zone,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    wall_time_utc=now_utc,
                    anchor_xy=anchor_xy,
                    confidence=track.confidence,
                )
                if threshold_event is not None:
                    events.append(threshold_event)

        # Evaluate active/grace sessions that were not present inside their zone on this frame.
        missing_keys = [key for key in list(self._active_sessions) if key not in present_keys]
        for key in missing_keys:
            session = self._active_sessions[key]
            zone = self._zones[session.zone_id]

            if session.state == DwellState.ACTIVE:
                session.state = DwellState.GRACE
                session.grace_missed_frames = 1
            else:
                session.grace_missed_frames += 1

            if self._is_grace_expired(session, zone, timestamp_sec):
                events.append(
                    self._finalize_session(
                        key,
                        wall_time_utc=now_utc,
                        exit_reason=ExitReason.NORMAL,
                        trigger="grace_expired",
                    )
                )

        return events

    def flush(self, *, wall_time_utc: datetime | None = None) -> list[ZoneEvent]:
        """Finalize all remaining open sessions at the end of a stream."""
        now_utc = wall_time_utc or datetime.now(UTC)
        events: list[ZoneEvent] = []
        for key in list(self._active_sessions):
            events.append(
                self._finalize_session(
                    key,
                    wall_time_utc=now_utc,
                    exit_reason=ExitReason.END_OF_STREAM,
                    trigger="stream_end",
                )
            )
        return events
