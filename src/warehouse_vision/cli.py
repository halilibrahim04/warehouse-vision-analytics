"""Command-line interface for Warehouse Vision Analytics."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from warehouse_vision import __version__
from warehouse_vision.config.loader import ConfigError, load_config
from warehouse_vision.contracts.models import TrackerType
from warehouse_vision.evaluation.benchmark import (
    BenchmarkRunner,
    BenchmarkRunResult,
    load_sweep_config,
)
from warehouse_vision.evaluation.ground_truth import load_ground_truth, load_mot_txt
from warehouse_vision.evaluation.mot_metrics import evaluate_mot
from warehouse_vision.pipeline.runner import PipelineRunner, RunResult, apply_runtime_overrides
from warehouse_vision.training.dataset_builder import (
    DatasetBuildResult,
    build_yolo_dataset,
    load_dataset_build_config,
)
from warehouse_vision.training.finetune import (
    TrainingResult,
    load_training_config,
    parse_batch_value,
    parse_cache_value,
    run_finetune,
)

app = typer.Typer(
    name="warehouse-vision",
    help="Modular fixed-camera video analytics CLI for warehouse, safety, and retail scenes.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"warehouse-vision-analytics {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show package version and exit.",
    ),
) -> None:
    """Root CLI callback."""


def execute_run(
    *,
    config: Path,
    source: str | None = None,
    camera_id: str | None = None,
    device: str | None = None,
    out: Path | None = None,
    tracker: TrackerType | None = None,
    max_frames: int | None = None,
    warmup_frames: int | None = None,
    ground_truth: Path | None = None,
    render_video: bool = False,
) -> RunResult:
    """Shared execution entry point used by both `warehouse-vision run` and `src.cli.run`."""
    parsed = load_config(config)
    effective = apply_runtime_overrides(
        parsed,
        camera_id=camera_id,
        source_uri=source,
        device=device,
        output_dir=out,
        tracker_type=tracker,
        max_frames=max_frames,
        warmup_frames=warmup_frames,
        render_video=True if render_video else None,
    )
    runner = PipelineRunner(
        effective,
        ground_truth_path=ground_truth,
        gt_camera_id=camera_id,
    )
    return runner.run()


def execute_benchmark(
    *,
    sweep_config: Path,
    data_root: Path | None = None,
    device: str = "auto",
    out: Path | None = None,
    max_frames: int | None = None,
    warmup_frames: int | None = None,
    fail_fast: bool = False,
) -> BenchmarkRunResult:
    """Shared execution entry point for `warehouse-vision benchmark` and `src.cli.benchmark`."""
    parsed_sweep = load_sweep_config(sweep_config)
    runner = BenchmarkRunner(
        parsed_sweep,
        data_root=data_root,
        output_dir=out,
        device=device,
        max_frames_override=max_frames,
        warmup_frames_override=warmup_frames,
        fail_fast=fail_fast,
    )
    return runner.run()


def execute_prepare_dataset(
    *,
    config: Path,
    data_root: Path | None = None,
    out: Path | None = None,
    frame_stride: int | None = None,
    max_frames_per_video: int | None = None,
    max_cameras_per_scene: int | None = None,
    min_box_area_px: float | None = None,
    max_empty_ratio: float | None = None,
    require_all_classes_in_train: bool | None = None,
) -> DatasetBuildResult:
    """Shared entry point for `warehouse-vision prepare-dataset` and `src.cli.prepare_dataset`."""
    parsed = load_dataset_build_config(config)
    updates: dict[str, object] = {}
    if data_root is not None:
        updates["data_root"] = str(data_root)
    if out is not None:
        updates["output_dir"] = str(out)
    if frame_stride is not None:
        updates["frame_stride"] = frame_stride
    if max_frames_per_video is not None:
        updates["max_frames_per_video"] = max_frames_per_video
    if max_cameras_per_scene is not None:
        updates["max_cameras_per_scene"] = max_cameras_per_scene
    if min_box_area_px is not None:
        updates["min_box_area_px"] = min_box_area_px
    if max_empty_ratio is not None:
        updates["max_empty_ratio"] = max_empty_ratio
    if require_all_classes_in_train is not None:
        updates["require_all_classes_in_train"] = require_all_classes_in_train
    effective = parsed.model_copy(update=updates) if updates else parsed
    return build_yolo_dataset(effective)


def execute_train(
    *,
    config: Path,
    base_model: str | None = None,
    run_name: str | None = None,
    dataset_yaml: Path | None = None,
    out: Path | None = None,
    device: str | None = None,
    epochs: int | None = None,
    patience: int | None = None,
    imgsz: int | None = None,
    batch: str | None = None,
    cache: str | None = None,
    workers: int | None = None,
    optimizer: str | None = None,
    lr0: float | None = None,
    lrf: float | None = None,
    warmup_epochs: float | None = None,
    hsv_h: float | None = None,
    hsv_s: float | None = None,
    hsv_v: float | None = None,
    scale: float | None = None,
    mosaic: float | None = None,
    mixup: float | None = None,
    close_mosaic: int | None = None,
    export_onnx: bool | None = None,
    checkpoint_sync_dir: Path | None = None,
    resume: Path | None = None,
) -> TrainingResult:
    """Shared entry point for `warehouse-vision train` and `src.cli.train`."""
    parsed = load_training_config(config)
    batch_val = parse_batch_value(batch) if batch is not None else None
    cache_val = parse_cache_value(cache) if cache is not None else None
    return run_finetune(
        parsed,
        base_model_override=base_model,
        run_name_override=run_name,
        dataset_yaml_override=dataset_yaml,
        output_dir_override=out,
        device_override=device,
        epochs_override=epochs,
        patience_override=patience,
        imgsz_override=imgsz,
        batch_override=batch_val,
        cache_override=cache_val,
        workers_override=workers,
        optimizer_override=optimizer,
        lr0_override=lr0,
        lrf_override=lrf,
        warmup_epochs_override=warmup_epochs,
        hsv_h_override=hsv_h,
        hsv_s_override=hsv_s,
        hsv_v_override=hsv_v,
        scale_override=scale,
        mosaic_override=mosaic,
        mixup_override=mixup,
        close_mosaic_override=close_mosaic,
        export_onnx_override=export_onnx,
        checkpoint_sync_dir=checkpoint_sync_dir,
        resume_path=resume,
    )


@app.command("validate-config")
def validate_config_cmd(
    config: Path = typer.Option(  # noqa: B008
        ...,
        "--config",
        "-c",
        help="Path to the YAML configuration file to validate.",
    ),
) -> None:
    """Validate a YAML pipeline configuration against Pydantic contracts."""
    try:
        parsed = load_config(config)
    except ConfigError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.secho(
        f"Valid config: camera_id='{parsed.camera_id}', "
        f"source={parsed.source.source_type}, "
        f"detector={parsed.detector.detector_type}, "
        f"tracker={parsed.tracker.tracker_type}, "
        f"zones={len(parsed.zones)}",
        fg=typer.colors.GREEN,
    )


@app.command("run")
def run_cmd(
    config: Path = typer.Option(  # noqa: B008
        ...,
        "--config",
        "-c",
        help="Path to YAML pipeline configuration.",
    ),
    source: str | None = typer.Option(
        None,
        "--source",
        help="Optional override for video path, RTSP URL, directory, or synthetic scenario.",
    ),
    camera_id: str | None = typer.Option(
        None,
        "--camera-id",
        help="Optional camera identifier override (auto-inferred from video stem if omitted).",
    ),
    device: str | None = typer.Option(
        None,
        "--device",
        help="Optional inference device override (e.g. cpu, cuda, auto).",
    ),
    out: Path | None = typer.Option(  # noqa: B008
        None,
        "--out",
        "--output-dir",
        help="Optional output directory override for JSONL/CSV/summary.json artifacts.",
    ),
    tracker: TrackerType | None = typer.Option(  # noqa: B008
        None,
        "--tracker",
        help="Optional tracker override (iou, mock, bytetrack, botsort).",
    ),
    max_frames: int | None = typer.Option(
        None,
        "--max-frames",
        min=1,
        help="Optional cap on the number of frames processed.",
    ),
    warmup_frames: int | None = typer.Option(
        None,
        "--warmup-frames",
        min=0,
        help="Number of initial warmup frames excluded from steady-state FPS/latency stats.",
    ),
    ground_truth: Path | None = typer.Option(  # noqa: B008
        None,
        "--ground-truth",
        help="Optional AI City JSON or MOTChallenge TXT ground truth to compute metrics.json.",
    ),
    render_video: bool = typer.Option(
        False,
        "--render-video",
        "--save-video",
        help="Enable annotated MP4 video output with ROI, IDs, dwell timers, and alerts.",
    ),
) -> None:
    """Run the video analytics pipeline from a YAML configuration."""
    try:
        result = execute_run(
            config=config,
            source=source,
            camera_id=camera_id,
            device=device,
            out=out,
            tracker=tracker,
            max_frames=max_frames,
            warmup_frames=warmup_frames,
            ground_truth=ground_truth,
            render_video=render_video,
        )
    except (ConfigError, FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        typer.secho(f"Run failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    summary = result.summary
    mot = summary.get("mot_metrics")
    mot_str = ""
    if isinstance(mot, dict):
        hota_s = f"{mot['hota']:.4f}" if mot.get("hota") is not None else "-"
        idf1_s = f"{mot['idf1']:.4f}" if mot.get("idf1") is not None else "-"
        mota_s = f"{mot['mota']:.4f}" if mot.get("mota") is not None else "-"
        mot_str = f" | HOTA={hota_s} IDF1={idf1_s} MOTA={mota_s} IDSW={mot['idsw']}"

    typer.secho(
        f"Completed camera='{summary['camera_id']}' | "
        f"frames={summary['frames_processed']} | "
        f"events={summary['total_events']} | "
        f"avg_fps={summary['avg_fps']}{mot_str} | "
        f"out={result.output_dir}",
        fg=typer.colors.GREEN,
    )


@app.command("evaluate")
def evaluate_cmd(
    gt_path: Path = typer.Option(  # noqa: B008
        ...,
        "--gt-path",
        "--ground-truth",
        help="Path to AI City ground_truth.json or MOTChallenge gt.txt file.",
    ),
    pred_path: Path = typer.Option(  # noqa: B008
        ...,
        "--pred-path",
        help="Path to tracker predictions in MOTChallenge .txt format.",
    ),
    camera_id: str | None = typer.Option(
        None,
        "--camera-id",
        help="Camera identifier for AI City ground_truth.json (e.g. Camera_0000).",
    ),
    iou_threshold: float = typer.Option(
        0.5,
        "--iou-threshold",
        min=0.05,
        max=1.0,
        help="IoU threshold for CLEAR MOT (MOTA, IDSW) and IDF1.",
    ),
    min_box_area_px: float = typer.Option(
        0.0,
        "--min-box-area-px",
        min=0.0,
        help="Minimum bounding box area in pixels for GT filtering.",
    ),
    out: Path | None = typer.Option(  # noqa: B008
        None,
        "--out",
        help="Optional output path to save evaluation JSON (e.g. metrics.json).",
    ),
) -> None:
    """Evaluate MOTChallenge prediction tracks against AI City JSON or MOT TXT ground truth."""
    try:
        gt_data = load_ground_truth(
            gt_path,
            camera_id=camera_id,
            gt_class_mapping={"person": "person"},
            ignore_unmapped_gt_classes=True,
            min_box_area_px=min_box_area_px,
        )
        pred_data = load_mot_txt(pred_path)
        result = evaluate_mot(gt_data.frames, pred_data.frames, iou_threshold=iou_threshold)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        typer.secho(f"Evaluation failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    payload = {
        **result.to_dict(),
        "camera_id": gt_data.camera_id,
        "ground_truth_path": str(gt_path),
        "pred_path": str(pred_path),
        "ground_truth_format": gt_data.source_format,
        "gt_stats": gt_data.stats,
    }
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    hota_s = f"{result.hota:.4f}" if result.hota is not None else "-"
    deta_s = f"{result.deta:.4f}" if result.deta is not None else "-"
    assa_s = f"{result.assa:.4f}" if result.assa is not None else "-"
    idf1_s = f"{result.idf1:.4f}" if result.idf1 is not None else "-"
    mota_s = f"{result.mota:.4f}" if result.mota is not None else "-"
    typer.secho(
        f"MOT Eval | HOTA={hota_s} (DetA={deta_s}, AssA={assa_s}) | "
        f"IDF1={idf1_s} | MOTA={mota_s} | IDSW={result.idsw}",
        fg=typer.colors.GREEN,
    )


@app.command("benchmark")
def benchmark_cmd(
    sweep_config: Path = typer.Option(  # noqa: B008
        ...,
        "--sweep-config",
        "-s",
        help="Path to the YAML ablation / benchmark sweep configuration.",
    ),
    data_root: Path | None = typer.Option(  # noqa: B008
        None,
        "--data-root",
        help="Optional dataset root directory used to resolve relative video and GT paths.",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Inference device for benchmark runs (e.g. cuda, cpu, auto).",
    ),
    out: Path | None = typer.Option(  # noqa: B008
        None,
        "--out",
        "--output-dir",
        help="Optional output directory for benchmark JSON, CSV, and Markdown reports.",
    ),
    max_frames: int | None = typer.Option(
        None,
        "--max-frames",
        min=1,
        help="Optional override capping frames processed per experiment.",
    ),
    warmup_frames: int | None = typer.Option(
        None,
        "--warmup-frames",
        min=0,
        help="Optional override for warmup frames excluded from steady-state FPS/latency.",
    ),
    fail_fast: bool = typer.Option(
        False,
        "--fail-fast",
        help="Abort immediately if any single experiment fails.",
    ),
) -> None:
    """Run a YAML ablation sweep and generate JSON, CSV, and Markdown comparison reports."""
    try:
        result = execute_benchmark(
            sweep_config=sweep_config,
            data_root=data_root,
            device=device,
            out=out,
            max_frames=max_frames,
            warmup_frames=warmup_frames,
            fail_fast=fail_fast,
        )
    except (ConfigError, FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        typer.secho(f"Benchmark failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    ok_count = sum(1 for row in result.rows if row.status == "ok")
    typer.secho(
        f"Benchmark '{result.sweep_name}' complete | ok={ok_count}/{len(result.rows)} | "
        f"report={result.markdown_path}",
        fg=typer.colors.GREEN,
    )


@app.command("prepare-dataset")
def prepare_dataset_cmd(
    config: Path = typer.Option(  # noqa: B008
        Path("configs/training/warehouse_3class.yaml"),
        "--config",
        "-c",
        help="Path to dataset/training YAML configuration.",
    ),
    data_root: Path | None = typer.Option(  # noqa: B008
        None,
        "--data-root",
        "--raw-root",
        help="Optional AI City dataset root directory override (e.g. /content/raw_aicity).",
    ),
    out: Path | None = typer.Option(  # noqa: B008
        None,
        "--out",
        "--output-dir",
        help="Optional output directory for YOLO images/labels/dataset.yaml.",
    ),
    frame_stride: int | None = typer.Option(
        None,
        "--frame-stride",
        min=1,
        help="Extract every N-th video frame (default from YAML).",
    ),
    max_frames_per_video: int | None = typer.Option(
        None,
        "--max-frames-per-video",
        min=1,
        help="Cap on extracted frames per camera video.",
    ),
    max_cameras_per_scene: int | None = typer.Option(
        None,
        "--max-cameras-per-scene",
        min=1,
        help="Cap on cameras processed per scene.",
    ),
    min_box_area_px: float | None = typer.Option(
        None,
        "--min-box-area-px",
        min=0.0,
        help="Minimum clipped box area in pixels.",
    ),
    max_empty_ratio: float | None = typer.Option(
        None,
        "--max-empty-ratio",
        min=0.0,
        max=1.0,
        help="Maximum fraction of background/empty frames retained per split.",
    ),
    require_all_classes_in_train: bool | None = typer.Option(
        None,
        "--require-all-classes-in-train/--allow-missing-classes",
        help="Fail fast if any target class has 0 instances in the training split.",
    ),
) -> None:
    """Convert AI City MTMC_Tracking_2026 scenes into a 3-class Ultralytics YOLO dataset."""
    try:
        result = execute_prepare_dataset(
            config=config,
            data_root=data_root,
            out=out,
            frame_stride=frame_stride,
            max_frames_per_video=max_frames_per_video,
            max_cameras_per_scene=max_cameras_per_scene,
            min_box_area_px=min_box_area_px,
            max_empty_ratio=max_empty_ratio,
            require_all_classes_in_train=require_all_classes_in_train,
        )
    except (ConfigError, FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        typer.secho(f"Dataset preparation failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    splits = result.stats["splits"]
    typer.secho(
        f"Dataset ready | train={splits['train']['total_images']} imgs | "
        f"val={splits['val']['total_images']} imgs | yaml={result.dataset_yaml_path}",
        fg=typer.colors.GREEN,
    )


@app.command("train")
def train_cmd(
    config: Path = typer.Option(  # noqa: B008
        Path("configs/training/warehouse_3class.yaml"),
        "--config",
        "-c",
        help="Path to training YAML configuration.",
    ),
    base_model: str | None = typer.Option(
        None,
        "--base-model",
        help="Optional override for base pretrained YOLO weights (e.g. yolo11s.pt, best.pt).",
    ),
    run_name: str | None = typer.Option(
        None,
        "--run-name",
        help="Optional override for Ultralytics run folder name and summary metadata.",
    ),
    dataset_yaml: Path | None = typer.Option(  # noqa: B008
        None,
        "--dataset-yaml",
        help="Optional override for YOLO dataset.yaml path.",
    ),
    out: Path | None = typer.Option(  # noqa: B008
        None,
        "--out",
        "--output-dir",
        help="Optional output directory for best.pt and train_summary.json.",
    ),
    device: str | None = typer.Option(
        None,
        "--device",
        help="Training device override (e.g. 0, cuda, cpu, auto).",
    ),
    epochs: int | None = typer.Option(
        None,
        "--epochs",
        min=1,
        help="Optional override for number of training epochs.",
    ),
    patience: int | None = typer.Option(
        None,
        "--patience",
        min=0,
        help="Optional override for EarlyStopping patience (0 disables early stopping).",
    ),
    imgsz: int | None = typer.Option(
        None,
        "--imgsz",
        min=320,
        help="Optional override for training image size.",
    ),
    batch: str | None = typer.Option(
        None,
        "--batch",
        help="Batch size override (int >=1, -1, float VRAM fraction e.g. 0.80, or 'auto').",
    ),
    cache: str | None = typer.Option(
        None,
        "--cache",
        help="Optional override for Ultralytics dataset cache ('ram', 'disk', or 'false').",
    ),
    workers: int | None = typer.Option(
        None,
        "--workers",
        min=0,
        help="Optional override for DataLoader worker count.",
    ),
    optimizer: str | None = typer.Option(
        None,
        "--optimizer",
        help="Optional optimizer override (e.g. SGD, AdamW, auto).",
    ),
    lr0: float | None = typer.Option(
        None,
        "--lr0",
        help="Optional override for initial learning rate (> 0).",
    ),
    lrf: float | None = typer.Option(
        None,
        "--lrf",
        help="Optional override for final learning rate factor (> 0).",
    ),
    warmup_epochs: float | None = typer.Option(
        None,
        "--warmup-epochs",
        min=0.0,
        help="Optional override for warmup epochs (>= 0).",
    ),
    hsv_h: float | None = typer.Option(
        None,
        "--hsv-h",
        min=0.0,
        max=1.0,
        help="Optional override for HSV hue jitter fraction in [0, 1].",
    ),
    hsv_s: float | None = typer.Option(
        None,
        "--hsv-s",
        min=0.0,
        max=1.0,
        help="Optional override for HSV saturation jitter fraction in [0, 1].",
    ),
    hsv_v: float | None = typer.Option(
        None,
        "--hsv-v",
        min=0.0,
        max=1.0,
        help="Optional override for HSV value/brightness jitter fraction in [0, 1].",
    ),
    scale: float | None = typer.Option(
        None,
        "--scale",
        min=0.0,
        max=1.0,
        help="Optional override for image scale augmentation gain in [0, 1].",
    ),
    mosaic: float | None = typer.Option(
        None,
        "--mosaic",
        min=0.0,
        max=1.0,
        help="Optional override for mosaic augmentation probability in [0, 1].",
    ),
    mixup: float | None = typer.Option(
        None,
        "--mixup",
        min=0.0,
        max=1.0,
        help="Optional override for mixup augmentation probability in [0, 1].",
    ),
    close_mosaic: int | None = typer.Option(
        None,
        "--close-mosaic",
        min=0,
        help="Optional override for final epochs without mosaic (>= 0).",
    ),
    export_onnx: bool | None = typer.Option(
        None,
        "--export-onnx/--no-export-onnx",
        help="Enable or disable exporting best.onnx alongside best.pt.",
    ),
    checkpoint_sync_dir: Path | None = typer.Option(  # noqa: B008
        None,
        "--checkpoint-sync-dir",
        help="Optional directory to atomically sync last.pt, best.pt, and results.csv every epoch.",
    ),
    resume: Path | None = typer.Option(  # noqa: B008
        None,
        "--resume",
        help="Optional path to a previous last.pt checkpoint to resume interrupted training.",
    ),
) -> None:
    """Fine-tune Ultralytics YOLO on the 3-class warehouse dataset."""
    try:
        result = execute_train(
            config=config,
            base_model=base_model,
            run_name=run_name,
            dataset_yaml=dataset_yaml,
            out=out,
            device=device,
            epochs=epochs,
            patience=patience,
            imgsz=imgsz,
            batch=batch,
            cache=cache,
            workers=workers,
            optimizer=optimizer,
            lr0=lr0,
            lrf=lrf,
            warmup_epochs=warmup_epochs,
            hsv_h=hsv_h,
            hsv_s=hsv_s,
            hsv_v=hsv_v,
            scale=scale,
            mosaic=mosaic,
            mixup=mixup,
            close_mosaic=close_mosaic,
            export_onnx=export_onnx,
            checkpoint_sync_dir=checkpoint_sync_dir,
            resume=resume,
        )
    except (ConfigError, FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        typer.secho(f"Training failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    m = result.summary["metrics"]
    typer.secho(
        f"Training complete | mAP50={m.get('mAP50')} | mAP50-95={m.get('mAP50_95')} | "
        f"best={result.best_weights_path} | summary={result.summary_json_path}",
        fg=typer.colors.GREEN,
    )


@app.command("synthetic-check")
def synthetic_check_cmd(
    config: Path = typer.Option(  # noqa: B008
        Path("configs/synthetic_demo.yaml"),
        "--config",
        "-c",
        help="Path to a synthetic YAML configuration.",
    ),
    tracker: TrackerType = typer.Option(  # noqa: B008
        TrackerType.IOU,
        "--tracker",
        help="Tracker backend to exercise during the synthetic smoke test (iou or mock).",
    ),
    out: Path | None = typer.Option(  # noqa: B008
        None,
        "--out",
        help="Optional output directory for smoke-test artifacts.",
    ),
) -> None:
    """Run a GPU-free local CPU smoke test covering detection, tracking, ROI, dwell, and sinks."""
    try:
        result = execute_run(
            config=config,
            device="cpu",
            out=out,
            tracker=tracker,
        )
    except (ConfigError, FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        typer.secho(f"Synthetic check failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    summary = result.summary
    typer.secho(
        f"Synthetic check OK | frames={summary['frames_processed']} | "
        f"events={summary['total_events']} | "
        f"violations={summary['event_counts_by_type'].get('SAFETY_VIOLATION', 0)} | "
        f"out={result.output_dir}",
        fg=typer.colors.GREEN,
    )


if __name__ == "__main__":
    app()
