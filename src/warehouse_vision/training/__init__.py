"""AI City -> YOLO 3-class dataset preparation and Ultralytics fine-tuning utilities."""

from warehouse_vision.training.dataset_builder import (
    CLASS_NAMES,
    GT_TYPE_TO_CLASS_ID,
    DatasetBuildConfig,
    DatasetBuildResult,
    build_yolo_dataset,
    clip_and_normalize_xyxy_to_xywh,
    load_dataset_build_config,
)
from warehouse_vision.training.finetune import (
    CacheOption,
    TrainingConfig,
    TrainingResult,
    load_training_config,
    parse_batch_value,
    parse_cache_value,
    run_finetune,
)
from warehouse_vision.training.log_stream import (
    ProgressLogFilter,
    StreamResult,
    filter_log_lines,
    is_progress_complete,
    is_progress_line,
    stream_subprocess_output,
    strip_ansi,
)
from warehouse_vision.training.scene_download import (
    DEFAULT_HF_DATASET_REPO,
    CameraSelection,
    SceneDownloadSummary,
    cleanup_raw_download_dir,
    download_selected_aicity_scenes,
    ensure_val_scene_symlink,
    select_diverse_cameras_from_gt,
)

__all__ = [
    "CLASS_NAMES",
    "DEFAULT_HF_DATASET_REPO",
    "GT_TYPE_TO_CLASS_ID",
    "CacheOption",
    "CameraSelection",
    "DatasetBuildConfig",
    "DatasetBuildResult",
    "ProgressLogFilter",
    "SceneDownloadSummary",
    "StreamResult",
    "TrainingConfig",
    "TrainingResult",
    "build_yolo_dataset",
    "cleanup_raw_download_dir",
    "clip_and_normalize_xyxy_to_xywh",
    "download_selected_aicity_scenes",
    "ensure_val_scene_symlink",
    "filter_log_lines",
    "is_progress_complete",
    "is_progress_line",
    "load_dataset_build_config",
    "load_training_config",
    "parse_batch_value",
    "parse_cache_value",
    "run_finetune",
    "select_diverse_cameras_from_gt",
    "stream_subprocess_output",
    "strip_ansi",
]
