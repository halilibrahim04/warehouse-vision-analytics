"""Unit tests for lazy-OpenCV OverlayRenderer and OpenCVVideoWriter."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from warehouse_vision.analytics.counting import LineCountSummary
from warehouse_vision.analytics.engine import FrameAnalyticsResult
from warehouse_vision.contracts.models import (
    CoordinateMode,
    DwellRecord,
    DwellState,
    EventType,
    FramePacket,
    Track,
    ZoneConfig,
    ZoneEvent,
    ZoneType,
)
from warehouse_vision.io.video_writer import OpenCVVideoWriter
from warehouse_vision.presentation.overlay import OverlayRenderer


class _FakeCV2:
    """Pure-Python mock OpenCV facade verifying drawing & video writing without real cv2."""

    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16

    def __init__(self, *, writer_opens: bool = True) -> None:
        self.writer_opens = writer_opens
        self.texts: list[str] = []
        self.calls: list[str] = []
        self.written_shapes: list[tuple[int, int, int]] = []
        self.released = False

    def getTextSize(
        self, text: str, _font: int, _scale: float, _thickness: int
    ) -> tuple[tuple[int, int], int]:
        return ((len(text) * 8, 12), 4)

    def fillPoly(self, _img: np.ndarray, _pts: list[Any], _color: tuple[int, int, int]) -> None:
        self.calls.append("fillPoly")

    def polylines(
        self,
        _img: np.ndarray,
        _pts: list[Any],
        _is_closed: bool,
        _color: tuple[int, int, int],
        _thickness: int,
        _line_type: int,
    ) -> None:
        self.calls.append("polylines")

    def line(
        self,
        _img: np.ndarray,
        _p1: tuple[int, int],
        _p2: tuple[int, int],
        _color: tuple[int, int, int],
        _thickness: int,
        _line_type: int,
    ) -> None:
        self.calls.append("line")

    def arrowedLine(
        self,
        _img: np.ndarray,
        _p1: tuple[int, int],
        _p2: tuple[int, int],
        _color: tuple[int, int, int],
        _thickness: int,
        _line_type: int,
        tipLength: float = 0.1,  # noqa: N803
    ) -> None:
        _ = tipLength
        self.calls.append("arrowedLine")

    def rectangle(
        self,
        _img: np.ndarray,
        _p1: tuple[int, int],
        _p2: tuple[int, int],
        _color: tuple[int, int, int],
        _thickness: int,
    ) -> None:
        self.calls.append("rectangle")

    def circle(
        self,
        _img: np.ndarray,
        _center: tuple[int, int],
        _radius: int,
        _color: tuple[int, int, int],
        _thickness: int,
    ) -> None:
        self.calls.append("circle")

    def putText(
        self,
        _img: np.ndarray,
        text: str,
        _org: tuple[int, int],
        _font: int,
        _scale: float,
        _color: tuple[int, int, int],
        _thickness: int,
        _line_type: int,
    ) -> None:
        self.calls.append("putText")
        self.texts.append(text)

    def addWeighted(
        self,
        src1: np.ndarray,
        alpha: float,
        src2: np.ndarray,
        beta: float,
        gamma: float,
    ) -> np.ndarray:
        self.calls.append("addWeighted")
        return np.clip(src1 * alpha + src2 * beta + gamma, 0, 255).astype(np.uint8)

    def VideoWriter_fourcc(self, *chars: str) -> int:
        assert len(chars) == 4
        return 12345

    def VideoWriter(
        self, _path: str, _fourcc: int, _fps: float, _size: tuple[int, int]
    ) -> _FakeVideoWriterHandle:
        return _FakeVideoWriterHandle(self)


class _FakeVideoWriterHandle:
    def __init__(self, facade: _FakeCV2) -> None:
        self._facade = facade

    def isOpened(self) -> bool:
        return self._facade.writer_opens

    def write(self, frame: np.ndarray) -> None:
        self._facade.written_shapes.append(tuple(frame.shape))

    def release(self) -> None:
        self._facade.released = True


def _sample_zones() -> list[ZoneConfig]:
    return [
        ZoneConfig(
            zone_id="safety_z",
            name="Hazard Zone",
            zone_type=ZoneType.RESTRICTED_SAFETY,
            coordinate_mode=CoordinateMode.PIXEL,
            polygon=[(50.0, 50.0), (250.0, 50.0), (250.0, 250.0), (50.0, 250.0)],
            target_classes=["person"],
        ),
        ZoneConfig(
            zone_id="gate_line",
            name="Main Gate",
            zone_type=ZoneType.COUNTING_LINE,
            coordinate_mode=CoordinateMode.PIXEL,
            polygon=[(320.0, 40.0), (320.0, 300.0)],
            target_classes=["person"],
            counting_direction=(1.0, 0.0),
        ),
    ]


def _sample_frame_and_analytics() -> tuple[FramePacket, list[Track], FrameAnalyticsResult]:
    frame = FramePacket(
        camera_id="Camera_0000",
        frame_index=25,
        timestamp_sec=2.5,
        width=640,
        height=360,
        image=None,
    )
    track = Track(
        track_id=7,
        bbox_xyxy=(120.0, 90.0, 180.0, 210.0),
        confidence=0.94,
        class_id=0,
        class_name="person",
        frame_index=25,
        timestamp_sec=2.5,
    )
    dwell = DwellRecord(
        session_id="Camera_0000-safety_z-t7-s1",
        camera_id="Camera_0000",
        zone_id="safety_z",
        track_id=7,
        class_name="person",
        state=DwellState.ACTIVE,
        entry_frame=0,
        entry_time_sec=0.0,
        last_seen_frame=25,
        last_seen_time_sec=2.5,
        active_dwell_sec=2.5,
        total_dwell_sec=2.5,
        violation_triggered=True,
        violation_time_sec=1.5,
    )
    event = ZoneEvent(
        event_id="evt-1",
        event_type=EventType.SAFETY_VIOLATION,
        camera_id="Camera_0000",
        zone_id="safety_z",
        zone_type=ZoneType.RESTRICTED_SAFETY,
        track_id=7,
        class_name="person",
        frame_index=25,
        timestamp_sec=2.5,
        wall_time_utc=datetime.now(UTC),
        dwell_sec=2.5,
        anchor_xy=(150.0, 210.0),
        confidence=0.94,
    )
    analytics = FrameAnalyticsResult(
        frame_index=25,
        timestamp_sec=2.5,
        events=[event],
        active_dwell_records=[dwell],
        zone_occupancy={"safety_z": 1},
        line_counts={"gate_line": LineCountSummary(zone_id="gate_line", in_count=2, out_count=1)},
    )
    return (frame, [track], analytics)


class TestOverlayAndVideoWriter:
    def test_overlay_renderer_with_fake_cv2_draws_zones_tracks_dwell_and_alerts(self) -> None:
        fake_cv2 = _FakeCV2()
        renderer = OverlayRenderer(_sample_zones(), cv2_module=fake_cv2)
        frame, tracks, analytics = _sample_frame_and_analytics()

        output = renderer.render(frame, tracks, analytics, live_fps=29.8)
        assert output.shape == (360, 640, 3)
        assert output.dtype == np.uint8

        assert "fillPoly" in fake_cv2.calls
        assert "polylines" in fake_cv2.calls
        assert "arrowedLine" in fake_cv2.calls
        assert "rectangle" in fake_cv2.calls

        combined_text = "\n".join(fake_cv2.texts)
        assert "Hazard Zone (occ:1) [ALERT]" in combined_text
        assert "Main Gate | IN:2 OUT:1" in combined_text
        assert "ID:7 | person | 0.94 | 2.5s | VIOLATION" in combined_text
        assert "SAFETY VIOLATION ACTIVE: safety_z" in combined_text
        assert "FPS: 29.8" in combined_text

    def test_video_writer_with_fake_cv2_and_validation(self, tmp_path: Path) -> None:
        fake_cv2 = _FakeCV2(writer_opens=True)
        out_mp4 = tmp_path / "nested" / "clip.mp4"
        canvas = np.zeros((360, 640, 3), dtype=np.uint8)

        with OpenCVVideoWriter(out_mp4, fps=10.0, cv2_module=fake_cv2) as writer:
            writer.write(canvas)
            writer.write(canvas)
            assert writer.frames_written == 2

        assert fake_cv2.written_shapes == [(360, 640, 3), (360, 640, 3)]
        assert fake_cv2.released is True

        # Reject invalid frame dimensions
        bad_writer = OpenCVVideoWriter(tmp_path / "bad.mp4", cv2_module=fake_cv2)
        with pytest.raises(ValueError, match="HxWx3"):
            bad_writer.write(np.zeros((100, 100), dtype=np.uint8))

        # Raise RuntimeError when backend cannot open writer
        fail_cv2 = _FakeCV2(writer_opens=False)
        fail_writer = OpenCVVideoWriter(tmp_path / "fail.mp4", cv2_module=fail_cv2)
        with pytest.raises(RuntimeError, match="Failed to open video writer"):
            fail_writer.write(canvas)

    def test_overlay_and_video_writer_real_opencv_mp4_generation(self, tmp_path: Path) -> None:
        renderer = OverlayRenderer(_sample_zones())
        frame, tracks, analytics = _sample_frame_and_analytics()

        rendered = renderer.render(frame, tracks, analytics, live_fps=10.0)
        assert rendered.shape == (360, 640, 3)
        # Rendered canvas must differ from uniform dark background (24)
        assert int(rendered.max()) > 24

        out_mp4 = tmp_path / "real_overlay.mp4"
        with OpenCVVideoWriter(out_mp4, fps=10.0) as writer:
            for _ in range(5):
                writer.write(rendered)

        assert out_mp4.is_file()
        assert out_mp4.stat().st_size > 0
