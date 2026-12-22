"""Strongly-typed Pydantic v2 data contracts for detections, tracks, zones, and pipeline configs."""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ZoneType(StrEnum):
    """Supported semantic roles for configured ROI zones."""

    RESTRICTED_SAFETY = "restricted_safety"
    DWELL_ZONE = "dwell_zone"
    COUNTING_ZONE = "counting_zone"
    COUNTING_LINE = "counting_line"


class CoordinateMode(StrEnum):
    """Coordinate system used by zone vertices."""

    NORMALIZED = "normalized"
    PIXEL = "pixel"


class AnchorPoint(StrEnum):
    """Spatial reference strategy for mapping a bounding box onto a zone."""

    BOTTOM_CENTER = "bottom_center"
    CENTER = "center"
    BBOX_OVERLAP = "bbox_overlap"


class EventType(StrEnum):
    """Domain events emitted by the analytics engine."""

    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    DWELL_THRESHOLD_REACHED = "DWELL_THRESHOLD_REACHED"
    SAFETY_VIOLATION = "SAFETY_VIOLATION"
    LINE_CROSS_IN = "LINE_CROSS_IN"
    LINE_CROSS_OUT = "LINE_CROSS_OUT"
    PROXIMITY_WARNING = "PROXIMITY_WARNING"
    FORKLIFT_NEAR_MISS = "FORKLIFT_NEAR_MISS"


class ProximityDistanceMode(StrEnum):
    """Distance measurement strategy for pedestrian-equipment proximity rules."""

    AUTO = "auto"
    HOMOGRAPHY_METERS = "homography_meters"
    RELATIVE_HEIGHT = "relative_height"
    NORMALIZED_FRAME = "normalized_frame"
    PIXEL = "pixel"


class DwellState(StrEnum):
    """Lifecycle states of a per-track dwell session inside a zone."""

    ACTIVE = "ACTIVE"
    GRACE = "GRACE"
    EXITED = "EXITED"


class ExitReason(StrEnum):
    """Reason a dwell session transitioned to `EXITED`."""

    NORMAL = "normal"
    END_OF_STREAM = "end_of_stream"


class SourceType(StrEnum):
    """Input stream sources supported by the frame reader layer."""

    VIDEO = "video"
    IMAGE_SEQUENCE = "image_sequence"
    RTSP = "rtsp"
    SYNTHETIC = "synthetic"


class DetectorType(StrEnum):
    """Supported object detector backends."""

    YOLO = "yolo"
    MOCK = "mock"


class TrackerType(StrEnum):
    """Supported multi-object tracker backends."""

    BYTETRACK = "bytetrack"
    BOTSORT = "botsort"
    IOU = "iou"
    MOCK = "mock"


def _validate_bbox_xyxy(
    bbox: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    if not all(math.isfinite(val) for val in bbox):
        raise ValueError("bbox_xyxy coordinates must be finite numbers")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy must satisfy x2 > x1 and y2 > y1")
    return bbox


class _BBoxMixin:
    """Shared geometric convenience properties for objects carrying bbox_xyxy."""

    bbox_xyxy: tuple[float, float, float, float]

    @property
    def width(self) -> float:
        return self.bbox_xyxy[2] - self.bbox_xyxy[0]

    @property
    def height(self) -> float:
        return self.bbox_xyxy[3] - self.bbox_xyxy[1]

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, _y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, y2)


class Detection(_BBoxMixin, BaseModel):
    """Raw per-frame object detector output."""

    model_config = ConfigDict(frozen=True)

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)

    @field_validator("bbox_xyxy")
    @classmethod
    def check_bbox(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        return _validate_bbox_xyxy(value)

    @field_validator("class_name")
    @classmethod
    def check_class_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("class_name must not be blank")
        return cleaned


class Track(_BBoxMixin, BaseModel):
    """Per-frame tracked object state with persistent identity."""

    model_config = ConfigDict(frozen=True)

    track_id: int = Field(ge=0)
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    age_frames: int = Field(default=1, ge=1)
    hits: int = Field(default=1, ge=1)
    time_since_update: int = Field(default=0, ge=0)
    velocity_xy: tuple[float, float] | None = None
    is_confirmed: bool = True

    @field_validator("bbox_xyxy")
    @classmethod
    def check_bbox(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        return _validate_bbox_xyxy(value)

    @field_validator("class_name")
    @classmethod
    def check_class_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("class_name must not be blank")
        return cleaned


class ZoneConfig(BaseModel):
    """YAML-backed configuration for a single ROI polygon or counting line."""

    model_config = ConfigDict(frozen=True)

    zone_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    zone_type: ZoneType
    polygon: list[tuple[float, float]]
    coordinate_mode: CoordinateMode = CoordinateMode.NORMALIZED
    target_classes: list[str] = Field(default_factory=lambda: ["person"], min_length=1)
    anchor_point: AnchorPoint = AnchorPoint.BOTTOM_CENTER
    min_overlap_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    min_dwell_sec: float = Field(default=0.0, ge=0.0)
    grace_period_sec: float = Field(default=1.0, ge=0.0)
    grace_max_frames: int | None = Field(default=None, ge=0)
    boundary_hysteresis_px: float = Field(default=4.0, ge=0.0)
    violation_cooldown_sec: float = Field(default=5.0, ge=0.0)
    counting_direction: tuple[float, float] | None = None
    enabled: bool = True
    color_bgr: tuple[int, int, int] | None = None

    @field_validator("zone_id", "name")
    @classmethod
    def check_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be blank")
        return cleaned

    @field_validator("target_classes")
    @classmethod
    def check_target_classes(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values if item.strip()]
        if len(cleaned) != len(values):
            raise ValueError("target_classes must not contain blank entries")
        return cleaned

    @field_validator("color_bgr")
    @classmethod
    def check_color_bgr(cls, value: tuple[int, int, int] | None) -> tuple[int, int, int] | None:
        if value is not None and any(channel < 0 or channel > 255 for channel in value):
            raise ValueError("color_bgr channels must be within [0, 255]")
        return value

    @field_validator("counting_direction")
    @classmethod
    def check_counting_direction(
        cls, value: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        if value is not None:
            dx, dy = value
            if not (math.isfinite(dx) and math.isfinite(dy)):
                raise ValueError("counting_direction must contain finite values")
            if math.hypot(dx, dy) == 0.0:
                raise ValueError("counting_direction must be a non-zero vector")
        return value

    @model_validator(mode="after")
    def validate_geometry(self) -> ZoneConfig:
        if self.zone_type == ZoneType.COUNTING_LINE:
            if len(self.polygon) != 2:
                raise ValueError("counting_line requires exactly 2 points")
            if self.polygon[0] == self.polygon[1]:
                raise ValueError("counting_line endpoints must be distinct")
        elif len(self.polygon) < 3:
            raise ValueError("Polygon zones require at least 3 vertices")

        for x, y in self.polygon:
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("Polygon coordinates must be finite numbers")
            if self.coordinate_mode == CoordinateMode.NORMALIZED:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError("Normalized polygon coordinates must lie within [0.0, 1.0]")
            elif x < 0.0 or y < 0.0:
                raise ValueError("Pixel polygon coordinates must be non-negative")

        return self


class ZoneEvent(BaseModel):
    """Immutable timestamped domain event emitted for reporting and alerting."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(min_length=1)
    event_type: EventType
    camera_id: str = Field(min_length=1)
    zone_id: str = Field(min_length=1)
    zone_type: ZoneType
    track_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    wall_time_utc: datetime
    dwell_sec: float = Field(default=0.0, ge=0.0)
    anchor_xy: tuple[float, float]
    confidence: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DwellRecord(BaseModel):
    """Snapshot or finalized record for a single track visit inside a zone."""

    model_config = ConfigDict(frozen=True)

    session_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    zone_id: str = Field(min_length=1)
    track_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    state: DwellState
    entry_frame: int = Field(ge=0)
    entry_time_sec: float = Field(ge=0.0)
    last_seen_frame: int = Field(ge=0)
    last_seen_time_sec: float = Field(ge=0.0)
    exit_frame: int | None = Field(default=None, ge=0)
    exit_time_sec: float | None = Field(default=None, ge=0.0)
    exit_reason: ExitReason | None = None
    active_dwell_sec: float = Field(ge=0.0)
    total_dwell_sec: float = Field(ge=0.0)
    grace_recovery_count: int = Field(default=0, ge=0)
    violation_triggered: bool = False
    violation_time_sec: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def validate_timeline(self) -> DwellRecord:
        if self.last_seen_frame < self.entry_frame:
            raise ValueError("last_seen_frame must be >= entry_frame")
        if self.last_seen_time_sec < self.entry_time_sec:
            raise ValueError("last_seen_time_sec must be >= entry_time_sec")
        if self.exit_frame is not None and self.exit_frame < self.entry_frame:
            raise ValueError("exit_frame must be >= entry_frame")
        if self.exit_time_sec is not None and self.exit_time_sec < self.entry_time_sec:
            raise ValueError("exit_time_sec must be >= entry_time_sec")
        if self.state == DwellState.EXITED and (
            self.exit_frame is None or self.exit_time_sec is None
        ):
            raise ValueError("EXITED DwellRecord requires both exit_frame and exit_time_sec")
        if self.state != DwellState.EXITED and self.exit_reason is not None:
            raise ValueError("exit_reason can only be set when state is EXITED")
        if self.violation_time_sec is not None and self.violation_time_sec < self.entry_time_sec:
            raise ValueError("violation_time_sec must be >= entry_time_sec")
        return self


class FramePacket(BaseModel):
    """Container carrying a decoded or synthetic frame together with timing metadata."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    camera_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    image: Any | None = None


class SourceConfig(BaseModel):
    """Input stream configuration loaded from YAML."""

    model_config = ConfigDict(frozen=True)

    source_type: SourceType = SourceType.SYNTHETIC
    uri: str = Field(min_length=1)
    fps_override: float | None = Field(default=None, gt=0.0)
    frame_width: int | None = Field(default=None, gt=0)
    frame_height: int | None = Field(default=None, gt=0)
    max_frames: int | None = Field(default=None, gt=0)
    reconnect_attempts: int = Field(default=3, ge=0)
    reconnect_delay_sec: float = Field(default=1.0, ge=0.0)


class DetectorConfig(BaseModel):
    """Object detector configuration loaded from YAML."""

    model_config = ConfigDict(frozen=True)

    detector_type: DetectorType = DetectorType.MOCK
    model_path: str | None = None
    device: str = "auto"
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    imgsz: int = Field(default=640, gt=0)
    class_mapping: dict[int, str] = Field(default_factory=lambda: {0: "person"})
    target_classes: list[str] = Field(default_factory=lambda: ["person"], min_length=1)


class TrackerConfig(BaseModel):
    """Multi-object tracker configuration loaded from YAML."""

    model_config = ConfigDict(frozen=True)

    tracker_type: TrackerType = TrackerType.MOCK
    det_thresh: float | None = Field(default=None, ge=0.0, le=1.0)
    track_high_thresh: float = Field(default=0.5, ge=0.0, le=1.0)
    track_low_thresh: float = Field(default=0.1, ge=0.0, le=1.0)
    new_track_thresh: float = Field(default=0.6, ge=0.0, le=1.0)
    match_thresh: float = Field(default=0.8, ge=0.0, le=1.0)
    track_buffer: int = Field(default=30, ge=1)
    per_class: bool = True
    with_reid: bool = False
    reid_weights: str | None = None
    cmc_method: str = "sparseOptFlow"
    extra_params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_thresholds(self) -> TrackerConfig:
        if self.track_low_thresh > self.track_high_thresh:
            raise ValueError("track_low_thresh must be <= track_high_thresh")
        return self


class ProximityRuleConfig(BaseModel):
    """YAML configuration for pedestrian-to-equipment near-miss / proximity OHS monitoring."""

    model_config = ConfigDict(frozen=True)

    rule_id: str = Field(default="forklift_pedestrian_proximity", min_length=1)
    name: str = Field(default="Forklift-Pedestrian Near Miss", min_length=1)
    person_class: str = Field(default="person", min_length=1)
    equipment_classes: list[str] = Field(
        default_factory=lambda: ["forklift", "pallet_truck"], min_length=1
    )
    distance_mode: ProximityDistanceMode = ProximityDistanceMode.AUTO
    max_distance_meters: float = Field(default=2.5, gt=0.0)
    max_distance_ratio: float = Field(default=1.2, gt=0.0)
    max_distance_px: float = Field(default=150.0, gt=0.0)
    min_duration_sec: float = Field(default=0.5, ge=0.0)
    grace_period_sec: float = Field(default=0.4, ge=0.0)
    cooldown_sec: float = Field(default=5.0, ge=0.0)
    invert_homography: bool = False
    event_type: EventType = EventType.PROXIMITY_WARNING
    enabled: bool = True

    @field_validator("event_type")
    @classmethod
    def check_proximity_event_type(cls, value: EventType) -> EventType:
        if value not in (EventType.PROXIMITY_WARNING, EventType.FORKLIFT_NEAR_MISS):
            raise ValueError(
                "ProximityRuleConfig.event_type must be PROXIMITY_WARNING or FORKLIFT_NEAR_MISS"
            )
        return value


class OutputConfig(BaseModel):
    """Reporting and video rendering output settings loaded from YAML."""

    model_config = ConfigDict(frozen=True)

    output_dir: str = Field(default="outputs/default", min_length=1)
    write_jsonl: bool = True
    write_csv: bool = True
    write_summary_json: bool = True
    write_mot_txt: bool = True
    render_video: bool = False
    video_filename: str = Field(default="annotated.mp4", min_length=1)
    video_codec: str = Field(default="mp4v", min_length=4, max_length=4)


class EvaluationConfig(BaseModel):
    """Ground-truth filtering and MOT evaluation parameters loaded from YAML."""

    model_config = ConfigDict(frozen=True)

    iou_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    min_box_area_px: float = Field(default=0.0, ge=0.0)
    gt_class_mapping: dict[str, str] = Field(default_factory=lambda: {"person": "person"})
    ignore_unmapped_gt_classes: bool = True


class PipelineConfig(BaseModel):
    """Top-level validated YAML configuration for a full analytics run."""

    model_config = ConfigDict(frozen=True)

    camera_id: str = Field(min_length=1)
    description: str = ""
    warmup_frames: int = Field(default=5, ge=0)
    calibration_path: str | None = None
    source: SourceConfig
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    zones: list[ZoneConfig] = Field(default_factory=list)
    proximity_rules: list[ProximityRuleConfig] = Field(default_factory=list)
    output: OutputConfig = Field(default_factory=OutputConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @model_validator(mode="after")
    def validate_unique_zone_ids(self) -> PipelineConfig:
        seen: set[str] = set()
        duplicates: list[str] = []
        for zone in self.zones:
            if zone.zone_id in seen:
                duplicates.append(zone.zone_id)
            seen.add(zone.zone_id)
        if duplicates:
            joined = ", ".join(sorted(set(duplicates)))
            raise ValueError(f"Duplicate zone_id values found in configuration: {joined}")

        seen_rules: set[str] = set()
        dup_rules: list[str] = []
        for rule in self.proximity_rules:
            if rule.rule_id in seen_rules:
                dup_rules.append(rule.rule_id)
            seen_rules.add(rule.rule_id)
        if dup_rules:
            joined_rules = ", ".join(sorted(set(dup_rules)))
            raise ValueError(f"Duplicate proximity rule_id values found: {joined_rules}")
        return self
