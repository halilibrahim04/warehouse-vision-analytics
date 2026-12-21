"""AI City (MTMC_Tracking_2026) JSON, calibration JSON, and MOTChallenge TXT readers."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MOTBox:
    """Normalized 0-based-frame bounding box record used by MOT ground truth and predictions."""

    frame_index: int
    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    class_name: str = "person"
    confidence: float = 1.0

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass(frozen=True)
class GroundTruthData:
    """Parsed ground-truth boxes indexed by 0-based `frame_index` along with filtering stats."""

    frames: dict[int, list[MOTBox]]
    source_format: str
    camera_id: str | None = None
    stats: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class CameraCalibration:
    """Per-camera calibration matrices parsed from AI City `calibration.json`."""

    camera_id: str
    sensor_type: str
    calibration_type: str | None
    homography: np.ndarray | None
    camera_matrix: np.ndarray | None
    intrinsic_matrix: np.ndarray | None
    extrinsic_matrix: np.ndarray | None
    coordinates: Any | None = None
    scale_factor: float | None = None
    translation_to_global: list[float] | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


def resolve_camera_id(
    camera_id: str | None = None,
    source_uri: str | Path | None = None,
) -> str | None:
    """Resolve camera identifier from an explicit argument or video filename stem."""
    if camera_id is not None and camera_id.strip():
        return camera_id.strip()
    if source_uri is None:
        return None
    raw = str(source_uri).strip()
    if not raw:
        return None
    stem = Path(raw).stem.strip()
    return stem or None


def _is_valid_xyxy(coords: Sequence[Any]) -> tuple[float, float, float, float] | None:
    if len(coords) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3]))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(val) for val in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _lookup_camera_bbox(
    visible_boxes: Mapping[str, Any],
    camera_id: str,
) -> Sequence[Any] | None:
    if camera_id in visible_boxes:
        val = visible_boxes[camera_id]
        return val if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) else None

    target_lower = camera_id.lower()
    for key, val in visible_boxes.items():
        if str(key).lower() == target_lower:
            return val if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) else None
    return None


def load_aicity_ground_truth(
    gt_path: str | Path,
    *,
    camera_id: str | None = None,
    source_uri: str | Path | None = None,
    gt_class_mapping: Mapping[str, str] | None = None,
    ignore_unmapped_gt_classes: bool = True,
    target_classes: Sequence[str] | None = None,
    min_box_area_px: float = 0.0,
) -> GroundTruthData:
    """Load AI City `MTMC_Tracking_2026` `ground_truth.json` for a specific camera.

    Expected schema:
        Root dict mapping 0-based string frame indices (`"0"`, `"1"`, ...) to lists of objects
        containing `"object type"`, `"object id"`, and `"2d bounding box visible"` (dict of
        `camera_id -> [x1, y1, x2, y2]`).
    """
    path = Path(gt_path)
    if not path.is_file():
        raise FileNotFoundError(f"AI City ground truth file not found: {path}")

    resolved_cam = resolve_camera_id(camera_id=camera_id, source_uri=source_uri)
    if resolved_cam is None:
        raise ValueError(
            "camera_id is required to read AI City ground_truth.json "
            "(pass --camera-id or a camera-named video source such as Camera_0000.mp4)"
        )

    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, Mapping):
        raise ValueError(f"Expected JSON object at root of '{path}', got {type(raw_data).__name__}")

    normalized_mapping: dict[str, str] = {}
    if gt_class_mapping is not None:
        normalized_mapping = {
            str(k).strip().lower(): str(v).strip()
            for k, v in gt_class_mapping.items()
            if str(k).strip() and str(v).strip()
        }

    allowed_classes = (
        {cls.strip().lower() for cls in target_classes if cls.strip()}
        if target_classes is not None
        else None
    )

    stats: dict[str, int] = {
        "frames_in_file": len(raw_data),
        "total_raw_objects": 0,
        "kept_boxes": 0,
        "skipped_other_camera": 0,
        "skipped_unmapped_class": 0,
        "skipped_filtered_class": 0,
        "skipped_invalid_bbox": 0,
        "skipped_small_box": 0,
    }
    frames: dict[int, list[MOTBox]] = {}

    for frame_key, objects in raw_data.items():
        try:
            frame_idx = int(frame_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-integer frame key '{frame_key}' in '{path}'") from exc
        if frame_idx < 0:
            raise ValueError(f"Negative frame index {frame_idx} in '{path}'")

        if not isinstance(objects, list):
            continue

        frame_boxes: list[MOTBox] = []
        for obj in objects:
            if not isinstance(obj, Mapping):
                continue
            stats["total_raw_objects"] += 1

            visible = obj.get("2d bounding box visible")
            if not isinstance(visible, Mapping):
                stats["skipped_other_camera"] += 1
                continue

            raw_bbox = _lookup_camera_bbox(visible, resolved_cam)
            if raw_bbox is None:
                stats["skipped_other_camera"] += 1
                continue

            raw_type = str(obj.get("object type", "")).strip()
            raw_type_lower = raw_type.lower()

            if normalized_mapping:
                mapped_class = normalized_mapping.get(raw_type_lower)
                if mapped_class is None:
                    if ignore_unmapped_gt_classes:
                        stats["skipped_unmapped_class"] += 1
                        continue
                    mapped_class = raw_type_lower or "unknown"
            else:
                mapped_class = raw_type_lower or "unknown"

            if allowed_classes is not None and mapped_class.lower() not in allowed_classes:
                stats["skipped_filtered_class"] += 1
                continue

            bbox_xyxy = _is_valid_xyxy(raw_bbox)
            if bbox_xyxy is None:
                stats["skipped_invalid_bbox"] += 1
                continue

            area = (bbox_xyxy[2] - bbox_xyxy[0]) * (bbox_xyxy[3] - bbox_xyxy[1])
            if min_box_area_px > 0.0 and area < min_box_area_px:
                stats["skipped_small_box"] += 1
                continue

            raw_id = obj.get("object id")
            if raw_id is None:
                stats["skipped_invalid_bbox"] += 1
                continue
            track_id = int(raw_id)

            frame_boxes.append(
                MOTBox(
                    frame_index=frame_idx,
                    track_id=track_id,
                    bbox_xyxy=bbox_xyxy,
                    class_name=mapped_class,
                    confidence=1.0,
                )
            )
            stats["kept_boxes"] += 1

        if frame_boxes:
            frames[frame_idx] = frame_boxes

    return GroundTruthData(
        frames=frames,
        source_format="aicity_json",
        camera_id=resolved_cam,
        stats=stats,
    )


def load_mot_txt(
    txt_path: str | Path,
    *,
    one_based_frames: bool = True,
    min_box_area_px: float = 0.0,
    skip_zero_conf: bool = True,
    default_class_name: str = "person",
) -> GroundTruthData:
    """Load standard MOTChallenge `.txt` (`frame,id,x,y,w,h,conf,...`) into 0-based `MOTBox` map."""
    path = Path(txt_path)
    if not path.is_file():
        raise FileNotFoundError(f"MOT text file not found: {path}")

    frames: dict[int, list[MOTBox]] = {}
    stats: dict[str, int] = {
        "total_raw_objects": 0,
        "kept_boxes": 0,
        "skipped_zero_conf": 0,
        "skipped_invalid_bbox": 0,
        "skipped_small_box": 0,
    }

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 6:
            continue
        stats["total_raw_objects"] += 1

        try:
            raw_frame = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            conf = float(parts[6]) if len(parts) > 6 and parts[6] != "" else 1.0
        except ValueError:
            stats["skipped_invalid_bbox"] += 1
            continue

        if skip_zero_conf and conf == 0.0:
            stats["skipped_zero_conf"] += 1
            continue

        frame_idx = raw_frame - 1 if one_based_frames else raw_frame
        if frame_idx < 0:
            stats["skipped_invalid_bbox"] += 1
            continue

        bbox_xyxy = _is_valid_xyxy((x, y, x + w, y + h))
        if bbox_xyxy is None:
            stats["skipped_invalid_bbox"] += 1
            continue

        area = (bbox_xyxy[2] - bbox_xyxy[0]) * (bbox_xyxy[3] - bbox_xyxy[1])
        if min_box_area_px > 0.0 and area < min_box_area_px:
            stats["skipped_small_box"] += 1
            continue

        frames.setdefault(frame_idx, []).append(
            MOTBox(
                frame_index=frame_idx,
                track_id=track_id,
                bbox_xyxy=bbox_xyxy,
                class_name=default_class_name,
                confidence=max(0.0, min(1.0, conf)) if conf >= 0.0 else 1.0,
            )
        )
        stats["kept_boxes"] += 1

    return GroundTruthData(
        frames=frames,
        source_format="mot_txt",
        camera_id=None,
        stats=stats,
    )


def load_ground_truth(
    gt_path: str | Path,
    *,
    camera_id: str | None = None,
    source_uri: str | Path | None = None,
    gt_class_mapping: Mapping[str, str] | None = None,
    ignore_unmapped_gt_classes: bool = True,
    target_classes: Sequence[str] | None = None,
    min_box_area_px: float = 0.0,
) -> GroundTruthData:
    """Auto-dispatch ground-truth loading for AI City `.json` or MOTChallenge `.txt` files."""
    path = Path(gt_path)
    if path.suffix.lower() == ".json":
        return load_aicity_ground_truth(
            path,
            camera_id=camera_id,
            source_uri=source_uri,
            gt_class_mapping=gt_class_mapping,
            ignore_unmapped_gt_classes=ignore_unmapped_gt_classes,
            target_classes=target_classes,
            min_box_area_px=min_box_area_px,
        )
    return load_mot_txt(path, min_box_area_px=min_box_area_px)


def _to_optional_matrix(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    return np.asarray(value, dtype=np.float64)


def load_camera_calibration(
    calibration_path: str | Path,
    camera_id: str,
) -> CameraCalibration:
    """Read homography and camera projection matrices for `camera_id` from `calibration.json`."""
    path = Path(calibration_path)
    if not path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object in '{path}', got {type(payload).__name__}")

    sensors = payload.get("sensors")
    if not isinstance(sensors, list):
        raise ValueError(f"Calibration file '{path}' does not contain a 'sensors' list")

    target_lower = camera_id.strip().lower()
    for sensor in sensors:
        if not isinstance(sensor, Mapping):
            continue
        sensor_id = str(sensor.get("id", "")).strip()
        if sensor_id.lower() != target_lower:
            continue

        raw_translation = sensor.get("translationToGlobalCoordinates")
        translation = (
            [float(v) for v in raw_translation] if isinstance(raw_translation, list) else None
        )
        raw_scale = sensor.get("scaleFactor")
        scale_factor = float(raw_scale) if isinstance(raw_scale, (int, float)) else None
        attributes = sensor.get("attributes")

        return CameraCalibration(
            camera_id=sensor_id,
            sensor_type=str(sensor.get("type", "camera")),
            calibration_type=(
                str(payload["calibrationType"]) if "calibrationType" in payload else None
            ),
            homography=_to_optional_matrix(sensor.get("homography")),
            camera_matrix=_to_optional_matrix(sensor.get("cameraMatrix")),
            intrinsic_matrix=_to_optional_matrix(sensor.get("intrinsicMatrix")),
            extrinsic_matrix=_to_optional_matrix(sensor.get("extrinsicMatrix")),
            coordinates=sensor.get("coordinates"),
            scale_factor=scale_factor,
            translation_to_global=translation,
            attributes=dict(attributes) if isinstance(attributes, Mapping) else {},
        )

    raise KeyError(f"Camera '{camera_id}' not found in sensors list of '{path}'")
