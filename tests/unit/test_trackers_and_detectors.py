"""Unit tests for CPU IoU tracker and lazy-loaded BoxMOT 26.x / YOLO adapters."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, TypedDict, Unpack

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
from warehouse_vision.trackers.boxmot_adapter import BoxMOTTrackerAdapter, _BoxMOTSymbols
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


# Exact BoxMOT 26.0.0 dataclass field mirrors for strict contract testing.
@dataclass
class _FakeByteTrackConfig:
    max_age: int = 30
    max_obs: int = 50
    min_hits: int = 3
    iou_threshold: float = 0.3
    asso_func: str = "iou"
    centroid_max_distance: float | None = None
    min_conf: float = 0.1
    track_thresh: float = 0.45
    match_thresh: float = 0.8
    second_match_thresh: float = 0.5
    unconfirmed_match_thresh: float = 0.7
    max_lost_frames: int = 30
    fuse_first_associate: bool = False
    fuse_unconfirmed_associate: bool = False
    motion_fusion: bool = False
    motion_fusion_lambda: float = 0.98
    motion_fusion_only_position: bool = False
    duplicate_distance_thresh: float = 0.15
    use_cmc: bool = False
    cmc_method: str = "sof"
    cmc_min_conf: float = 0.5


@dataclass
class _FakeBotSortConfig:
    max_age: int = 30
    max_obs: int = 50
    min_hits: int = 3
    iou_threshold: float = 0.3
    asso_func: str = "iou"
    centroid_max_distance: float | None = None
    track_high_thresh: float = 0.5
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.6
    max_lost_frames: int = 30
    match_thresh: float = 0.8
    proximity_thresh: float = 0.5
    appearance_thresh: float = 0.25
    use_cmc: bool = True
    cmc_method: str = "sof"
    cmc_min_conf: float = 0.5
    fuse_first_associate: bool = False
    fuse_unconfirmed_associate: bool = False
    motion_fusion: bool = False
    motion_fusion_lambda: float = 0.98
    motion_fusion_only_position: bool = False
    fuse_iou: bool = False
    alpha_fixed_emb: float = 0.95
    duplicate_distance_thresh: float = 0.15
    use_embeddings: bool = True
    second_match_thresh: float = 0.5
    unconfirmed_match_thresh: float = 0.7
    unconfirmed_emb_scale: float = 0.5
    removed_stracks_buffer: int = 30
    det_thresh: float = 0.5


@dataclass
class _FakeReIDConfig:
    model: str = "osnet_x0_25_msmt17"
    device: str = "cpu"
    precision: str = "fp32"
    preprocessing: str = "default"
    batch_size: int = 32
    image_size: tuple[int, int] = (256, 128)
    embedding_dim: int = 512
    allow_download: bool = True


class _FakeTrackResultsObject:
    """Mimics BoxMOT v26 structured TrackResults return object."""

    def __init__(
        self,
        xyxy: np.ndarray,
        ids: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xyxy = xyxy
        self.id = ids
        self.conf = conf
        self.cls = cls


@dataclass
class _FakeSingleTrackObject:
    xyxy: tuple[float, float, float, float]
    track_id: int
    conf: float
    cls: int


class _FakeBoxTrackerOptions(TypedDict, total=False):
    per_class: bool
    max_age: int
    det_thresh: float


class _FakeBoxMOTByteTrack:
    def __init__(
        self,
        config: _FakeByteTrackConfig | None = None,
        **kwargs: Unpack[_FakeBoxTrackerOptions],
    ) -> None:
        assert isinstance(config, _FakeByteTrackConfig)
        self.config = config
        self.tracker_options = dict(kwargs)
        self.seen_det_shapes: list[tuple[int, ...]] = []
        self.seen_det_dtypes: list[np.dtype[Any]] = []
        self.return_mode = "ndarray8"

    def update(self, dets: np.ndarray, frame: np.ndarray) -> Any:
        assert frame.ndim == 3 and frame.shape[2] == 3
        self.seen_det_shapes.append(dets.shape)
        self.seen_det_dtypes.append(dets.dtype)
        if len(dets) == 0:
            return np.empty((0, 8), dtype=np.float32)
        if self.return_mode == "results_obj":
            return _FakeTrackResultsObject(
                xyxy=dets[:, :4],
                ids=np.asarray([42.0] * len(dets)),
                conf=dets[:, 4],
                cls=dets[:, 5],
            )
        if self.return_mode == "track_list":
            return [
                _FakeSingleTrackObject(
                    xyxy=(float(r[0]), float(r[1]), float(r[2]), float(r[3])),
                    track_id=55,
                    conf=float(r[4]),
                    cls=int(r[5]),
                )
                for r in dets
            ]
        # Classic (N, 8) ndarray: [x1, y1, x2, y2, track_id, conf, cls, det_idx]
        return np.asarray(
            [[r[0], r[1], r[2], r[3], 42.0, r[4], r[5], 0.0] for r in dets],
            dtype=np.float32,
        )


class _FakeBoxMOTBotSort:
    def __init__(
        self,
        config: _FakeBotSortConfig | None = None,
        *,
        reid: _FakeReIDConfig | None = None,
        **kwargs: Unpack[_FakeBoxTrackerOptions],
    ) -> None:
        assert isinstance(config, _FakeBotSortConfig)
        assert reid is None or isinstance(reid, _FakeReIDConfig)
        self.config = config
        self.reid = reid
        self.tracker_options = dict(kwargs)
        self.seen_det_shapes: list[tuple[int, ...]] = []

    def update(self, dets: np.ndarray, frame: np.ndarray) -> Any:
        assert frame.ndim == 3 and frame.shape[2] == 3
        self.seen_det_shapes.append(dets.shape)
        if len(dets) == 0:
            return np.empty((0, 7), dtype=np.float32)
        return np.asarray(
            [[r[0], r[1], r[2], r[3], 99.0, r[4], r[5]] for r in dets],
            dtype=np.float32,
        )


def _fake_boxmot_symbols() -> _BoxMOTSymbols:
    return _BoxMOTSymbols(
        byte_track_cls=_FakeBoxMOTByteTrack,
        byte_track_config_cls=_FakeByteTrackConfig,
        bot_sort_cls=_FakeBoxMOTBotSort,
        bot_sort_config_cls=_FakeBotSortConfig,
        reid_config_cls=_FakeReIDConfig,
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

        for idx in (1, 2, 3):
            assert tracker.update([], _frame(idx)) == []

        reappeared = tracker.update([_det(150.0, 200.0, frame_index=4)], _frame(4))
        assert reappeared[0].track_id == 2


class TestLazyVisionAdapters:
    def test_boxmot_bytetrack_v26_config_mapping_empty_dets_and_return_formats(self) -> None:
        assert "boxmot" not in sys.modules

        cfg = TrackerConfig(
            tracker_type=TrackerType.BYTETRACK,
            det_thresh=0.15,
            track_high_thresh=0.55,
            track_low_thresh=0.12,
            match_thresh=0.82,
            track_buffer=45,
            per_class=True,
            with_reid=False,
            extra_params={"min_hits": 2, "unknown_legacy_kwarg": 123},
        )

        # Without symbols_loader in lightweight CPU .venv, raises actionable ImportError.
        real_adapter = BoxMOTTrackerAdapter(cfg, class_mapping={0: "person"})
        with pytest.raises(ImportError, match=r"\.\[vision\]"):
            real_adapter.update([_det(100.0, 200.0, frame_index=0)], _frame(0))

        adapter = BoxMOTTrackerAdapter(
            cfg,
            class_mapping={0: "person"},
            symbols_loader=_fake_boxmot_symbols,
        )

        # Frame 0: classic (N, 8) ndarray return
        trks_0 = adapter.update([_det(100.0, 200.0, frame_index=0)], _frame(0))
        backend = adapter._backend
        assert isinstance(backend, _FakeBoxMOTByteTrack)
        assert backend.config.track_thresh == pytest.approx(0.55)
        assert backend.config.min_conf == pytest.approx(0.12)
        assert backend.config.match_thresh == pytest.approx(0.82)
        assert backend.config.max_lost_frames == 45
        assert backend.config.max_age == 45
        assert backend.config.min_hits == 2
        assert backend.tracker_options["per_class"] is True
        assert backend.tracker_options["max_age"] == 45
        assert backend.tracker_options["det_thresh"] == pytest.approx(0.15)
        assert len(trks_0) == 1
        assert trks_0[0].track_id == 42
        assert trks_0[0].class_name == "person"
        assert trks_0[0].velocity_xy is None

        # Frame 1: BoxMOT v26 TrackResults object return
        backend.return_mode = "results_obj"
        trks_1 = adapter.update([_det(112.0, 204.0, frame_index=1)], _frame(1))
        assert len(trks_1) == 1
        assert trks_1[0].track_id == 42
        assert trks_1[0].hits == 2
        assert trks_1[0].velocity_xy == pytest.approx((12.0, 4.0))

        # Frame 2: Iterable of per-track objects
        backend.return_mode = "track_list"
        trks_2 = adapter.update([_det(120.0, 204.0, frame_index=2)], _frame(2))
        assert len(trks_2) == 1
        assert trks_2[0].track_id == 55

        # Frame 3: Empty detections passed as (0, 6) float32 ndarray
        backend.return_mode = "ndarray8"
        assert adapter.update([], _frame(3)) == []
        assert backend.seen_det_shapes[-1] == (0, 6)
        assert backend.seen_det_dtypes[-1] == np.float32

    def test_boxmot_botsort_v26_without_reid(self) -> None:
        cfg = TrackerConfig(
            tracker_type=TrackerType.BOTSORT,
            track_high_thresh=0.52,
            track_low_thresh=0.11,
            new_track_thresh=0.63,
            match_thresh=0.78,
            track_buffer=45,
            per_class=False,
            with_reid=False,
            reid_weights="weights/osnet_x0_25_msmt17.pt",
        )
        adapter = BoxMOTTrackerAdapter(
            cfg,
            class_mapping={0: "person"},
            device="cuda",
            det_thresh=0.15,
            symbols_loader=_fake_boxmot_symbols,
        )
        trks = adapter.update([_det(200.0, 240.0, frame_index=0)], _frame(0))
        backend = adapter._backend
        assert isinstance(backend, _FakeBoxMOTBotSort)
        assert backend.config.det_thresh == pytest.approx(0.15)
        assert backend.config.track_high_thresh == pytest.approx(0.52)
        assert backend.config.track_low_thresh == pytest.approx(0.11)
        assert backend.config.new_track_thresh == pytest.approx(0.63)
        assert backend.config.match_thresh == pytest.approx(0.78)
        assert backend.config.max_lost_frames == 45
        assert backend.config.max_age == 45
        assert backend.config.use_embeddings is False
        assert backend.reid is None
        assert backend.tracker_options["per_class"] is False
        assert backend.tracker_options["max_age"] == 45
        assert backend.tracker_options["det_thresh"] == pytest.approx(0.15)
        assert len(trks) == 1
        assert trks[0].track_id == 99

    def test_boxmot_botsort_v26_with_reid_cuda_and_cpu(self) -> None:
        # CUDA with explicit model path -> fp16 + allow_download=True
        cfg_cuda = TrackerConfig(
            tracker_type=TrackerType.BOTSORT,
            track_high_thresh=0.5,
            track_low_thresh=0.1,
            new_track_thresh=0.6,
            match_thresh=0.8,
            track_buffer=30,
            with_reid=True,
            reid_weights="osnet_x0_25_msmt17.pt",
        )
        adapter_cuda = BoxMOTTrackerAdapter(
            cfg_cuda,
            class_mapping={0: "person"},
            device="cuda",
            symbols_loader=_fake_boxmot_symbols,
        )
        # Missing frame image must fail when with_reid=True
        with pytest.raises(ValueError, match="with_reid=True"):
            adapter_cuda.update([], _frame(0, with_image=False))

        trks = adapter_cuda.update([_det(150.0, 220.0, frame_index=0)], _frame(0, with_image=True))
        backend_cuda = adapter_cuda._backend
        assert isinstance(backend_cuda, _FakeBoxMOTBotSort)
        assert backend_cuda.config.use_embeddings is True
        assert backend_cuda.reid is not None
        assert backend_cuda.reid.model == "osnet_x0_25_msmt17.pt"
        assert backend_cuda.reid.device == "cuda"
        assert backend_cuda.reid.precision == "fp16"
        assert backend_cuda.reid.allow_download is True
        assert len(trks) == 1

        # CPU with reid_weights=None -> preserves ReIDConfig default model & fp32
        cfg_cpu = TrackerConfig(tracker_type=TrackerType.BOTSORT, with_reid=True, reid_weights=None)
        adapter_cpu = BoxMOTTrackerAdapter(
            cfg_cpu,
            class_mapping={0: "person"},
            device="cpu",
            symbols_loader=_fake_boxmot_symbols,
        )
        adapter_cpu.update([], _frame(0, with_image=True))
        backend_cpu = adapter_cpu._backend
        assert isinstance(backend_cpu, _FakeBoxMOTBotSort)
        assert backend_cpu.reid is not None
        assert backend_cpu.reid.model == "osnet_x0_25_msmt17"
        assert backend_cpu.reid.device == "cpu"
        assert backend_cpu.reid.precision == "fp32"
        assert backend_cpu.reid.allow_download is True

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
