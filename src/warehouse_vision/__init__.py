"""Warehouse Vision Analytics package."""

from warehouse_vision.config.loader import ConfigError, load_config, validate_config_dict
from warehouse_vision.contracts.models import (
    AnchorPoint,
    CoordinateMode,
    Detection,
    DetectorConfig,
    DetectorType,
    DwellRecord,
    DwellState,
    EvaluationConfig,
    EventType,
    FramePacket,
    OutputConfig,
    PipelineConfig,
    SourceConfig,
    SourceType,
    Track,
    TrackerConfig,
    TrackerType,
    ZoneConfig,
    ZoneEvent,
    ZoneType,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnchorPoint",
    "ConfigError",
    "CoordinateMode",
    "Detection",
    "DetectorConfig",
    "DetectorType",
    "DwellRecord",
    "DwellState",
    "EvaluationConfig",
    "EventType",
    "FramePacket",
    "OutputConfig",
    "PipelineConfig",
    "SourceConfig",
    "SourceType",
    "Track",
    "TrackerConfig",
    "TrackerType",
    "ZoneConfig",
    "ZoneEvent",
    "ZoneType",
    "load_config",
    "validate_config_dict",
]
