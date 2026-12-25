"""Compatibility entrypoint (`python -m src.cli.prepare_dataset`) for YOLO dataset prep."""

from __future__ import annotations

from pathlib import Path

import typer

from warehouse_vision.cli import execute_prepare_dataset
from warehouse_vision.config.loader import ConfigError

prepare_dataset_app = typer.Typer(
    name="src.cli.prepare_dataset",
    help="Compatibility dataset builder mirroring `warehouse-vision prepare-dataset`.",
    add_completion=False,
)


@prepare_dataset_app.command()
def main(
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
        help="Extract every N-th video frame.",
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
    """Convert AI City scenes into a 3-class Ultralytics YOLO dataset."""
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


if __name__ == "__main__":
    prepare_dataset_app()
