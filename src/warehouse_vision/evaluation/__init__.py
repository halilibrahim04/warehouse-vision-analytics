"""Ground-truth loaders (AI City MTMC JSON, MOTChallenge TXT) and MOT evaluation metrics."""

from warehouse_vision.evaluation.benchmark import (
    BenchmarkExperimentSpec,
    BenchmarkGridSpec,
    BenchmarkRow,
    BenchmarkRunner,
    BenchmarkRunResult,
    BenchmarkSceneSpec,
    BenchmarkSweepConfig,
    load_sweep_config,
    render_benchmark_markdown,
)
from warehouse_vision.evaluation.ground_truth import (
    CameraCalibration,
    GroundTruthData,
    MOTBox,
    load_aicity_ground_truth,
    load_camera_calibration,
    load_ground_truth,
    load_mot_txt,
    resolve_camera_id,
)
from warehouse_vision.evaluation.mot_metrics import (
    MOTMetricsResult,
    compute_macro_mot_metrics,
    evaluate_mot,
    evaluate_mot_by_class,
)

__all__ = [
    "BenchmarkExperimentSpec",
    "BenchmarkGridSpec",
    "BenchmarkRow",
    "BenchmarkRunResult",
    "BenchmarkRunner",
    "BenchmarkSceneSpec",
    "BenchmarkSweepConfig",
    "CameraCalibration",
    "GroundTruthData",
    "MOTBox",
    "MOTMetricsResult",
    "compute_macro_mot_metrics",
    "evaluate_mot",
    "evaluate_mot_by_class",
    "load_aicity_ground_truth",
    "load_camera_calibration",
    "load_ground_truth",
    "load_mot_txt",
    "load_sweep_config",
    "render_benchmark_markdown",
    "resolve_camera_id",
]
