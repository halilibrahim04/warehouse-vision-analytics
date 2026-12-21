"""Lazy-imported Ultralytics YOLO detector adapter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from warehouse_vision.contracts.models import Detection, DetectorConfig, FramePacket
from warehouse_vision.detectors.base import BaseDetector


class YOLODetector(BaseDetector):
    """Wraps Ultralytics YOLO behind `BaseDetector` without requiring torch at import time."""

    def __init__(
        self,
        config: DetectorConfig,
        *,
        device: str | None = None,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._config = config
        self._device = device or config.device
        self._model_loader = model_loader
        self._model: Any | None = None
        self._target_classes = frozenset(config.target_classes)

    def _resolve_device(self) -> str:
        if self._device != "auto":
            return self._device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        weights = self._config.model_path or "yolo11n.pt"
        if self._model_loader is not None:
            self._model = self._model_loader(weights)
            return self._model

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "YOLODetector requires optional [vision] dependencies (`ultralytics`). "
                'Install them in your GPU environment via `pip install -e ".[vision]"`.'
            ) from exc

        self._model = YOLO(weights)
        return self._model

    def detect(self, frame: FramePacket) -> list[Detection]:
        if frame.image is None:
            raise ValueError("YOLODetector requires `frame.image` to be populated")

        model = self._ensure_model()
        device = self._resolve_device()
        class_ids = sorted(self._config.class_mapping.keys()) or None

        results = model.predict(
            source=frame.image,
            conf=self._config.confidence_threshold,
            iou=self._config.iou_threshold,
            imgsz=self._config.imgsz,
            device=device,
            classes=class_ids,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()

        detections: list[Detection] = []
        for coords, conf, cls_val in zip(xyxy_arr, conf_arr, cls_arr, strict=True):
            cls_id = int(cls_val)
            class_name = self._config.class_mapping.get(cls_id)
            if class_name is None or class_name not in self._target_classes:
                continue
            x1, y1, x2, y2 = (
                float(coords[0]),
                float(coords[1]),
                float(coords[2]),
                float(coords[3]),
            )
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_id=cls_id,
                    class_name=class_name,
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                )
            )

        return detections
