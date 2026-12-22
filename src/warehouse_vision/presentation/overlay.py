"""Lazy-OpenCV overlay renderer for ROI polygons, counting lines, tracks, dwell, and alerts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from warehouse_vision.analytics.engine import FrameAnalyticsResult
from warehouse_vision.contracts.models import (
    DwellRecord,
    EventType,
    FramePacket,
    Track,
    ZoneConfig,
    ZoneType,
)
from warehouse_vision.geometry.roi import ROIEngine

_DEFAULT_ZONE_COLORS: dict[ZoneType, tuple[int, int, int]] = {
    ZoneType.RESTRICTED_SAFETY: (0, 0, 235),
    ZoneType.DWELL_ZONE: (0, 165, 255),
    ZoneType.COUNTING_ZONE: (40, 200, 40),
    ZoneType.COUNTING_LINE: (0, 220, 120),
}


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Overlay rendering requires OpenCV (`opencv-python-headless` or `opencv-python`). "
            "Install OpenCV or disable `--render-video`."
        ) from exc
    return cv2


@dataclass(frozen=True)
class OverlayStyle:
    """Visual styling constants for frame annotations."""

    zone_fill_alpha: float = 0.22
    zone_thickness: int = 2
    line_thickness: int = 3
    box_thickness: int = 2
    font_scale: float = 0.55
    font_thickness: int = 1
    violation_color_bgr: tuple[int, int, int] = (0, 0, 255)
    dwell_color_bgr: tuple[int, int, int] = (0, 180, 255)
    normal_track_color_bgr: tuple[int, int, int] = (60, 220, 60)
    text_color_bgr: tuple[int, int, int] = (255, 255, 255)
    hud_bg_bgr: tuple[int, int, int] = (25, 25, 25)


class OverlayRenderer:
    """Draws ROI zones, counting lines, tracks, live dwell timers, and violation warnings."""

    def __init__(
        self,
        zones: list[ZoneConfig],
        *,
        style: OverlayStyle | None = None,
        cv2_module: Any | None = None,
    ) -> None:
        self._roi_engine = ROIEngine(zones)
        self._style = style or OverlayStyle()
        self._cv2 = cv2_module

    def _get_cv2(self) -> Any:
        if self._cv2 is None:
            self._cv2 = _import_cv2()
        return self._cv2

    def _build_canvas(self, frame: FramePacket) -> np.ndarray:
        if frame.image is not None:
            return np.array(frame.image, copy=True)
        return np.full((frame.height, frame.width, 3), 24, dtype=np.uint8)

    def _draw_label_box(
        self,
        cv2: Any,
        canvas: np.ndarray,
        text: str,
        origin: tuple[int, int],
        bg_color: tuple[int, int, int],
        *,
        font_scale: float | None = None,
    ) -> None:
        scale = font_scale if font_scale is not None else self._style.font_scale
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = self._style.font_thickness
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

        x = max(0, min(origin[0], canvas.shape[1] - tw - 8))
        y = max(th + 6, min(origin[1], canvas.shape[0] - baseline - 4))
        cv2.rectangle(canvas, (x, y - th - 6), (x + tw + 8, y + baseline + 2), bg_color, -1)
        cv2.putText(
            canvas,
            text,
            (x + 4, y - 2),
            font,
            scale,
            self._style.text_color_bgr,
            thickness,
            cv2.LINE_AA,
        )

    def render(
        self,
        frame: FramePacket,
        tracks: list[Track],
        analytics: FrameAnalyticsResult,
        *,
        live_fps: float | None = None,
    ) -> np.ndarray:
        """Render all zone, track, dwell, counting, and alert overlays onto a BGR image copy."""
        cv2 = self._get_cv2()
        canvas = self._build_canvas(frame)
        height, width = canvas.shape[:2]

        # Index active dwell sessions by track_id and violated zones.
        dwell_by_track: dict[int, list[DwellRecord]] = {}
        violating_zones: set[str] = set()
        violating_tracks: set[int] = set()

        for rec in analytics.active_dwell_records:
            dwell_by_track.setdefault(rec.track_id, []).append(rec)
            if rec.violation_triggered:
                violating_zones.add(rec.zone_id)
                violating_tracks.add(rec.track_id)

        frame_violation_events = [
            evt for evt in analytics.events if evt.event_type == EventType.SAFETY_VIOLATION
        ]
        for evt in frame_violation_events:
            violating_zones.add(evt.zone_id)
            violating_tracks.add(evt.track_id)

        # 1. Draw polygon ROI zones with semi-transparent fill and counting lines.
        overlay = canvas.copy()
        compiled_zones = self._roi_engine.get_compiled_zones(width, height)
        for compiled in compiled_zones:
            cfg = compiled.config
            base_color = cfg.color_bgr or _DEFAULT_ZONE_COLORS.get(cfg.zone_type, (200, 200, 200))
            pts = np.asarray(
                [(int(round(px)), int(round(py))) for px, py in compiled.pixel_vertices],
                dtype=np.int32,
            )

            if cfg.zone_type == ZoneType.COUNTING_LINE:
                p1 = (int(pts[0][0]), int(pts[0][1]))
                p2 = (int(pts[1][0]), int(pts[1][1]))
                cv2.line(canvas, p1, p2, base_color, self._style.line_thickness, cv2.LINE_AA)
                if compiled.in_direction_unit is not None:
                    mid_x = int((p1[0] + p2[0]) / 2)
                    mid_y = int((p1[1] + p2[1]) / 2)
                    tip_x = int(round(mid_x + compiled.in_direction_unit[0] * 28.0))
                    tip_y = int(round(mid_y + compiled.in_direction_unit[1] * 28.0))
                    cv2.arrowedLine(
                        canvas,
                        (mid_x, mid_y),
                        (tip_x, tip_y),
                        base_color,
                        2,
                        cv2.LINE_AA,
                        tipLength=0.35,
                    )
                continue

            is_violated = cfg.zone_id in violating_zones
            draw_color = self._style.violation_color_bgr if is_violated else base_color
            cv2.fillPoly(overlay, [pts], draw_color)

        alpha = max(0.0, min(1.0, self._style.zone_fill_alpha))
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0)

        # Draw crisp outlines and zone labels after blending.
        for compiled in compiled_zones:
            cfg = compiled.config
            base_color = cfg.color_bgr or _DEFAULT_ZONE_COLORS.get(cfg.zone_type, (200, 200, 200))
            pts = np.asarray(
                [(int(round(px)), int(round(py))) for px, py in compiled.pixel_vertices],
                dtype=np.int32,
            )

            if cfg.zone_type == ZoneType.COUNTING_LINE:
                p1 = (int(pts[0][0]), int(pts[0][1]))
                p2 = (int(pts[1][0]), int(pts[1][1]))
                cv2.line(canvas, p1, p2, base_color, self._style.line_thickness, cv2.LINE_AA)
                line_sum = analytics.line_counts.get(cfg.zone_id)
                in_c = line_sum.in_count if line_sum else 0
                out_c = line_sum.out_count if line_sum else 0
                label = f"{cfg.name} | IN:{in_c} OUT:{out_c}"
                self._draw_label_box(cv2, canvas, label, (p1[0] + 6, p1[1] + 22), base_color)
                continue

            is_violated = cfg.zone_id in violating_zones
            draw_color = self._style.violation_color_bgr if is_violated else base_color
            thickness = self._style.zone_thickness + (2 if is_violated else 0)
            cv2.polylines(canvas, [pts], True, draw_color, thickness, cv2.LINE_AA)
            occ = analytics.zone_occupancy.get(cfg.zone_id, 0)
            status_tag = " [ALERT]" if is_violated else ""
            label = f"{cfg.name} (occ:{occ}){status_tag}"
            anchor_x = int(pts[0][0]) + 4
            anchor_y = int(pts[0][1]) + 20
            self._draw_label_box(cv2, canvas, label, (anchor_x, anchor_y), draw_color)

        # 2. Draw tracks with ID, class name, live dwell timer, and violation tag.
        for track in tracks:
            x1, y1, x2, y2 = (int(round(v)) for v in track.bbox_xyxy)
            track_records = dwell_by_track.get(track.track_id, [])
            max_dwell = max((r.total_dwell_sec for r in track_records), default=0.0)
            in_violation = track.track_id in violating_tracks

            if in_violation:
                box_color = self._style.violation_color_bgr
            elif track_records:
                box_color = self._style.dwell_color_bgr
            else:
                box_color = self._style.normal_track_color_bgr

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, self._style.box_thickness)

            parts = [f"ID:{track.track_id}", track.class_name, f"{track.confidence:.2f}"]
            if track_records:
                parts.append(f"{max_dwell:.1f}s")
            if in_violation:
                parts.append("VIOLATION")
            self._draw_label_box(cv2, canvas, " | ".join(parts), (x1, y1 - 4), box_color)

            ax, ay = track.bottom_center
            cv2.circle(canvas, (int(round(ax)), int(round(ay))), 4, box_color, -1)

        # 2b. Draw proximity warning lines and distance labels between person and equipment.
        triggered_proximity = [alert for alert in analytics.proximity_alerts if alert.triggered]
        for alert in triggered_proximity:
            p1 = (int(round(alert.person_anchor_xy[0])), int(round(alert.person_anchor_xy[1])))
            p2 = (
                int(round(alert.equipment_anchor_xy[0])),
                int(round(alert.equipment_anchor_xy[1])),
            )
            cv2.line(canvas, p1, p2, self._style.violation_color_bgr, 3, cv2.LINE_AA)
            cv2.circle(canvas, p1, 6, self._style.violation_color_bgr, -1)
            cv2.circle(canvas, p2, 6, self._style.violation_color_bgr, -1)
            mid_x = int((p1[0] + p2[0]) / 2)
            mid_y = int((p1[1] + p2[1]) / 2)
            if alert.distance_unit == "px":
                dist_label = f"NEAR MISS {alert.distance_value:.0f}px"
            else:
                dist_label = f"NEAR MISS {alert.distance_value:.2f}{alert.distance_unit}"
            self._draw_label_box(
                cv2,
                canvas,
                dist_label,
                (mid_x, mid_y - 6),
                self._style.violation_color_bgr,
            )

        # 3. Draw HUD bar and active safety violation / proximity alert banners.
        fps_str = f" | FPS: {live_fps:.1f}" if live_fps is not None else ""
        hud_text = (
            f"CAM: {frame.camera_id} | Frame: {frame.frame_index} | "
            f"t={frame.timestamp_sec:.2f}s | Tracks: {len(tracks)}{fps_str}"
        )
        self._draw_label_box(cv2, canvas, hud_text, (10, 26), self._style.hud_bg_bgr)

        banner_y = 56
        if violating_zones:
            alert_zones = ", ".join(sorted(violating_zones))
            alert_text = f"SAFETY VIOLATION ACTIVE: {alert_zones}"
            self._draw_label_box(
                cv2,
                canvas,
                alert_text,
                (10, banner_y),
                self._style.violation_color_bgr,
                font_scale=0.65,
            )
            banner_y += 30

        if triggered_proximity:
            prox_text = f"PROXIMITY WARNING ACTIVE ({len(triggered_proximity)} pair)"
            self._draw_label_box(
                cv2,
                canvas,
                prox_text,
                (10, banner_y),
                self._style.violation_color_bgr,
                font_scale=0.65,
            )

        return canvas
