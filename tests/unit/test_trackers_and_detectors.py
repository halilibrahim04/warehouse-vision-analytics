"""Unit tests for CPU IoU tracker and lazy-loaded BoxMOT/YOLO adapters."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from warehouse_vision.contracts.models import (
    Detection,
    DetectorConfig,
    DetectorType,
    FramePacket,
    TrackerConfig,
    TrackerType,
)
from warehouse_vision.detectors.yolo import YOLODetector
from warehouse_vision.trackers.boxmot_adapter import BoxMOTTrackerAdapter
from warehouse_vision.trackers.iou import IoUTracker


def _frame(idx: int, *, with_image: bool = False) -> FramePacket:
    img = np.zeros((480, 640, 3), dtype=np.uint8) if with_image else None
    return FramePacket(
        camera_id="cam_test",
        frame_index=idx,
        timestamp_sec=round(idx * 0.1, 4),
        width=640,
        height=480,
        image=img,
    )


def _det(
    cx: float,
    cy: float,
    *,
    frame_index: int,
    w: float = 60.0,
    h: float = 120.0,
    conf: float = 0.9,
    class_id: int = 0,
    class_name: str = "person",
) -> Detection:
    return Detection(
        bbox_xyxy=(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0),
        confidence=conf,
        class_id=class_id,
        class_name=class_name,
        frame_index=frame_index,
        timestamp_sec=round(frame_index * 0.1, 4),
    )


class TestIoUTracker:
    def test_preserves_id_across_motion_and_brief_dropout(self) -> None:
        tracker = IoUTracker(TrackerConfig(tracker_type=TrackerType.IOU, track_buffer=5))
        seen_ids: list[int] = []

        for idx in range(12):
            if idx in (5, 6):
                dets: list[Detection] = []
            else:
                cx = 100.0 + 10.0 * idx
                dets = [_det(cx, 240.0, frame_index=idx)]
            tracks = tracker.update(dets, _frame(idx))
            if idx in (5, 6):
                assert tracks == []
            else:
                assert len(tracks) == 1
                seen_ids.append(tracks[0].track_id)

        assert set(seen_ids) == {1}

    def test_two_stage_low_confidence_association_and_class_separation(self) -> None:
        cfg = TrackerConfig(
            tracker_type=TrackerType.IOU,
            track_high_thresh=0.6,
            track_low_thresh=0.2,
            new_track_thresh=0.6,
            track_buffer=5,
        )
        tracker = IoUTracker(cfg)

        # Frame 0: one person and one forklift overlapping in the same region.
        t0 = tracker.update(
            [
                _det(200.0, 240.0, frame_index=0, conf=0.9, class_id=0, class_name="person"),
                _det(
                    205.0,
                    240.0,
                    frame_index=0,
                    w=90.0,
                    h=110.0,
                    conf=0.88,
                    class_id=1,
                    class_name="forklift",
                ),
            ],
            _frame(0),
        )
        id_by_class = {t.class_name: t.track_id for t in t0}
        assert len(id_by_class) == 2

        # Frame 1: person confidence drops to 0.35 (low stage), forklift stays high.
        t1 = tracker.update(
            [
                _det(205.0, 240.0, frame_index=1, conf=0.35, class_id=0, class_name="person"),
                _det(
                    210.0,
                    240.0,
                    frame_index=1,
                    w=90.0,
                    h=110.0,
                    conf=0.88,
                    class_id=1,
                    class_name="forklift",
                ),
            ],
            _frame(1),
        )
        assert {t.class_name: t.track_id for t in t1} == id_by_class

    def test_spawns_new_id_after_track_buffer_expires(self) -> None:
        tracker = IoUTracker(TrackerConfig(tracker_type=TrackerType.IOU, track_buffer=2))
        first = tracker.update([_det(150.0, 200.0, frame_index=0)], _frame(0))
        assert first[0].track_id == 1

        # 3 missed frames exceed track_buffer=2.
        for idx in (1, 2, 3):
            assert tracker.update([], _frame(idx)) == []

        reappeared = tracker.update([_det(150.0, 200.0, frame_index=4)], _frame(4))
        assert reappeared[0].track_id == 2


class TestLazyVisionAdapters:
    def test_boxmot_adapter_is_lazy_imported_and_converts_tracks(self) -> None:
        # Importing warehouse_vision.trackers must NOT pull boxmot into local CPU environment.
        assert "boxmot" not in sys.modules

        cfg = TrackerConfig(tracker_type=TrackerType.BYTETRACK, with_reid=False)

        # Without backend_factory in CPU .venv, calling update raises actionable ImportError.
        real_adapter = BoxMOTTrackerAdapter(cfg, class_mapping={0: "person"})
        with pytest.raises(ImportError, match=r"\.\[vision\]"):
            real_adapter.update([_det(100.0, 200.0, frame_index=0)], _frame(0))

        # With injected mock backend, verify full Detection <-> numpy <-> Track conversion.
        class _FakeBoxMOT:
            def __init__(self) -> None:
                self.calls = 0

            def update(self, dets: np.ndarray, img: np.ndarray) -> np.ndarray:
                self.calls += 1
                assert dets.ndim == 2 and dets.shape[1] == 6
                assert img.ndim == 3
                if len(dets) == 0:
                    return np.empty((0, 7), dtype=np.float32)
                return np.asarray(
                    [[dets[0, 0], dets[0, 1], dets[0, 2], dets[0, 3], 42.0, dets[0, 4], dets[0, 5]]]
                )

        fake = _FakeBoxMOT()
        adapter = BoxMOTTrackerAdapter(
            cfg,
            class_mapping={0: "person"},
            backend_factory=lambda _c, _d: fake,
        )

        trks_0 = adapter.update([_det(100.0, 200.0, frame_index=0)], _frame(0))
        assert len(trks_0) == 1
        assert trks_0[0].track_id == 42
        assert trks_0[0].class_name == "person"
        assert trks_0[0].velocity_xy is None

        trks_1 = adapter.update([_det(112.0, 204.0, frame_index=1)], _frame(1))
        assert trks_1[0].hits == 2
        assert trks_1[0].velocity_xy == pytest.approx((12.0, 4.0))

        assert adapter.update([], _frame(2)) == []

    def test_botsort_reid_requires_frame_image(self) -> None:
        cfg = TrackerConfig(tracker_type=TrackerType.BOTSORT, with_reid=True)
        adapter = BoxMOTTrackerAdapter(
            cfg,
            class_mapping={0: "person"},
            backend_factory=lambda _c, _d: object(),
        )
        with pytest.raises(ValueError, match="with_reid=True"):
            adapter.update([], _frame(0, with_image=False))

    def test_yolo_detector_lazy_import_and_mocked_inference(self) -> None:
        assert "ultralytics" not in sys.modules
        cfg = DetectorConfig(
            detector_type=DetectorType.YOLO,
            model_path="yolo11n.pt",
            class_mapping={0: "person"},
            target_classes=["person"],
        )
        real_det = YOLODetector(cfg, device="cpu")
        with pytest.raises(ImportError, match=r"\.\[vision\]"):
            real_det.detect(_frame(0, with_image=True))

        class _Tensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def cpu(self) -> _Tensor:
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

        class _Boxes:
            xyxy = _Tensor(np.asarray([[10.0, 20.0, 60.0, 140.0], [5.0, 5.0, 50.0, 50.0]]))
            conf = _Tensor(np.asarray([0.92, 0.85]))
            cls = _Tensor(np.asarray([0.0, 2.0]))

            def __len__(self) -> int:
                return 2

        class _Result:
            boxes = _Boxes()

        class _FakeYOLO:
            def predict(self, **_kwargs: object) -> list[_Result]:
                return [_Result()]

        mocked_det = YOLODetector(cfg, device="cpu", model_loader=lambda _w: _FakeYOLO())
        dets = mocked_det.detect(_frame(0, with_image=True))
        assert len(dets) == 1
        assert dets[0].class_name == "person"
        assert dets[0].bbox_xyxy == (10.0, 20.0, 60.0, 140.0)
