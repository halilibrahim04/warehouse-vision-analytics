"""Forklift / PalletTruck to pedestrian proximity (near-miss) OHS rule engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from warehouse_vision.contracts.models import (
    EventType,
    ProximityDistanceMode,
    ProximityRuleConfig,
    Track,
    ZoneEvent,
    ZoneType,
)

_EPS = 1e-9


@dataclass(frozen=True)
class ActiveProximityAlert:
    """Snapshot of an active pedestrian-equipment proximity hazard for visualization and logging."""

    rule_id: str
    rule_name: str
    person_track_id: int
    equipment_track_id: int
    equipment_class: str
    person_anchor_xy: tuple[float, float]
    equipment_anchor_xy: tuple[float, float]
    distance_value: float
    distance_unit: str
    duration_sec: float
    triggered: bool
    event_type: EventType


@dataclass
class _ProximityPairState:
    entry_time_sec: float
    last_seen_time_sec: float
    in_grace: bool = False
    triggered_in_session: bool = False
    alert_active: bool = False


def project_to_ground_plane(
    point_xy: tuple[float, float],
    homography: np.ndarray,
    *,
    invert: bool = False,
    scale_factor: float = 1.0,
) -> tuple[float, float] | None:
    """Project an image pixel `(u, v)` onto the ground plane using a 3x3 homography matrix."""
    if homography.shape != (3, 3):
        raise ValueError(f"Homography must have shape (3, 3), got {homography.shape}")
    h_mat = np.linalg.inv(homography) if invert else homography
    vec = np.asarray([point_xy[0], point_xy[1], 1.0], dtype=np.float64)
    projected = h_mat @ vec
    w = float(projected[2])
    if abs(w) < _EPS or not math.isfinite(w):
        return None
    return (float(projected[0] / w) * scale_factor, float(projected[1] / w) * scale_factor)


def compute_pair_distance(
    person_track: Track,
    equipment_track: Track,
    rule: ProximityRuleConfig,
    *,
    frame_width: int,
    frame_height: int,
    homography: np.ndarray | None = None,
    scale_factor: float = 1.0,
) -> tuple[float, float, str] | None:
    """Compute `(distance_value, threshold, unit)` between a person and equipment track."""
    p_anchor = person_track.bottom_center
    e_anchor = equipment_track.bottom_center

    use_homography = rule.distance_mode == ProximityDistanceMode.HOMOGRAPHY_METERS or (
        rule.distance_mode == ProximityDistanceMode.AUTO and homography is not None
    )
    if use_homography:
        if homography is None:
            return None
        p_world = project_to_ground_plane(
            p_anchor,
            homography,
            invert=rule.invert_homography,
            scale_factor=scale_factor,
        )
        e_world = project_to_ground_plane(
            e_anchor,
            homography,
            invert=rule.invert_homography,
            scale_factor=scale_factor,
        )
        if p_world is None or e_world is None:
            return None
        dist_m = math.hypot(p_world[0] - e_world[0], p_world[1] - e_world[1])
        return (dist_m, rule.max_distance_meters, "m")

    pixel_dist = math.hypot(p_anchor[0] - e_anchor[0], p_anchor[1] - e_anchor[1])
    if rule.distance_mode in (ProximityDistanceMode.AUTO, ProximityDistanceMode.RELATIVE_HEIGHT):
        ratio = pixel_dist / max(person_track.height, 1.0)
        return (ratio, rule.max_distance_ratio, "x")
    if rule.distance_mode == ProximityDistanceMode.NORMALIZED_FRAME:
        diag = math.hypot(float(frame_width), float(frame_height))
        norm_dist = pixel_dist / max(diag, 1.0)
        return (norm_dist, rule.max_distance_ratio, "norm")
    return (pixel_dist, rule.max_distance_px, "px")


class ProximityMonitor:
    """Stateful OHS monitor tracking sustained near-miss pairs with grace period and cooldown."""

    def __init__(
        self,
        camera_id: str,
        rules: list[ProximityRuleConfig],
        *,
        homography: np.ndarray | None = None,
        scale_factor: float = 1.0,
    ) -> None:
        self._camera_id = camera_id
        self._rules = [rule for rule in rules if rule.enabled]
        self._homography = homography
        self._scale_factor = float(scale_factor)
        self._pairs: dict[tuple[str, int, int], _ProximityPairState] = {}
        self._last_emit_time: dict[tuple[str, int, int], float] = {}
        self._warning_counts: dict[str, int] = {rule.rule_id: 0 for rule in self._rules}
        self._event_seq: int = 0

    def reset(self) -> None:
        self._pairs.clear()
        self._last_emit_time.clear()
        self._warning_counts = {rule.rule_id: 0 for rule in self._rules}
        self._event_seq = 0

    def get_summary(self) -> dict[str, dict[str, Any]]:
        summary: dict[str, dict[str, Any]] = {}
        for rule in self._rules:
            active_count = sum(
                1
                for (rid, _pid, _eid), st in self._pairs.items()
                if rid == rule.rule_id and st.alert_active
            )
            summary[rule.rule_id] = {
                "name": rule.name,
                "person_class": rule.person_class,
                "equipment_classes": list(rule.equipment_classes),
                "distance_mode": rule.distance_mode.value,
                "homography_enabled": self._homography is not None,
                "warnings_emitted": self._warning_counts.get(rule.rule_id, 0),
                "active_hazards": active_count,
            }
        return summary

    def update(
        self,
        *,
        frame_index: int,
        timestamp_sec: float,
        frame_width: int,
        frame_height: int,
        tracks: list[Track],
        wall_time_utc: datetime | None = None,
    ) -> tuple[list[ZoneEvent], list[ActiveProximityAlert]]:
        """Evaluate all enabled proximity rules and return `(events, active_alerts)`."""
        if not self._rules:
            return ([], [])

        now_utc = wall_time_utc or datetime.now(UTC)
        events: list[ZoneEvent] = []
        active_alerts: list[ActiveProximityAlert] = []
        observed_keys: set[tuple[str, int, int]] = set()

        for rule in self._rules:
            person_cls = rule.person_class.lower()
            equip_classes = {c.lower() for c in rule.equipment_classes}
            persons = [t for t in tracks if t.class_name.lower() == person_cls]
            equips = [t for t in tracks if t.class_name.lower() in equip_classes]

            for person in persons:
                for equip in equips:
                    if person.track_id == equip.track_id:
                        continue
                    dist_info = compute_pair_distance(
                        person,
                        equip,
                        rule,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        homography=self._homography,
                        scale_factor=self._scale_factor,
                    )
                    if dist_info is None:
                        continue
                    dist_val, threshold, unit = dist_info
                    if dist_val > threshold + _EPS:
                        continue

                    key = (rule.rule_id, person.track_id, equip.track_id)
                    observed_keys.add(key)
                    state = self._pairs.get(key)

                    if state is None:
                        state = _ProximityPairState(
                            entry_time_sec=timestamp_sec,
                            last_seen_time_sec=timestamp_sec,
                        )
                        self._pairs[key] = state
                    elif state.in_grace:
                        if (
                            timestamp_sec - state.last_seen_time_sec
                        ) > rule.grace_period_sec + _EPS:
                            state = _ProximityPairState(
                                entry_time_sec=timestamp_sec,
                                last_seen_time_sec=timestamp_sec,
                            )
                            self._pairs[key] = state
                        else:
                            state.in_grace = False
                            state.last_seen_time_sec = timestamp_sec
                    else:
                        state.last_seen_time_sec = timestamp_sec

                    duration = max(0.0, timestamp_sec - state.entry_time_sec)
                    if duration + _EPS >= rule.min_duration_sec:
                        state.alert_active = True
                        if not state.triggered_in_session:
                            last_emit = self._last_emit_time.get(key)
                            cooldown_ok = (
                                last_emit is None
                                or rule.cooldown_sec <= 0.0
                                or (timestamp_sec - last_emit) + _EPS >= rule.cooldown_sec
                            )
                            if cooldown_ok:
                                state.triggered_in_session = True
                                self._last_emit_time[key] = timestamp_sec
                                self._warning_counts[rule.rule_id] = (
                                    self._warning_counts.get(rule.rule_id, 0) + 1
                                )
                                self._event_seq += 1
                                events.append(
                                    ZoneEvent(
                                        event_id=(
                                            f"{self._camera_id}-{frame_index}-{rule.rule_id}"
                                            f"-p{person.track_id}-e{equip.track_id}"
                                            f"-{rule.event_type.value}-{self._event_seq}"
                                        ),
                                        event_type=rule.event_type,
                                        camera_id=self._camera_id,
                                        zone_id=rule.rule_id,
                                        zone_type=ZoneType.RESTRICTED_SAFETY,
                                        track_id=person.track_id,
                                        class_name=person.class_name,
                                        frame_index=frame_index,
                                        timestamp_sec=timestamp_sec,
                                        wall_time_utc=now_utc,
                                        dwell_sec=round(duration, 6),
                                        anchor_xy=person.bottom_center,
                                        confidence=min(person.confidence, equip.confidence),
                                        metadata={
                                            "rule_name": rule.name,
                                            "equipment_track_id": equip.track_id,
                                            "equipment_class": equip.class_name,
                                            "distance_value": round(dist_val, 4),
                                            "distance_threshold": round(threshold, 4),
                                            "distance_unit": unit,
                                            "duration_sec": round(duration, 4),
                                            "person_anchor": list(person.bottom_center),
                                            "equipment_anchor": list(equip.bottom_center),
                                        },
                                    )
                                )

                    active_alerts.append(
                        ActiveProximityAlert(
                            rule_id=rule.rule_id,
                            rule_name=rule.name,
                            person_track_id=person.track_id,
                            equipment_track_id=equip.track_id,
                            equipment_class=equip.class_name,
                            person_anchor_xy=person.bottom_center,
                            equipment_anchor_xy=equip.bottom_center,
                            distance_value=round(dist_val, 4),
                            distance_unit=unit,
                            duration_sec=round(duration, 4),
                            triggered=state.alert_active,
                            event_type=rule.event_type,
                        )
                    )

        # Advance grace / prune unobserved pairs
        rule_by_id = {rule.rule_id: rule for rule in self._rules}
        for key in list(self._pairs):
            if key in observed_keys:
                continue
            state = self._pairs[key]
            rule = rule_by_id[key[0]]
            state.in_grace = True
            if (timestamp_sec - state.last_seen_time_sec) > rule.grace_period_sec + _EPS:
                del self._pairs[key]

        return (events, active_alerts)
