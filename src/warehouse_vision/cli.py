"""Command-line interface for Warehouse Vision Analytics."""

from __future__ import annotations

from pathlib import Path

import typer

from warehouse_vision import __version__
from warehouse_vision.config.loader import ConfigError, load_config
from warehouse_vision.contracts.models import TrackerType
from warehouse_vision.pipeline.runner import PipelineRunner, RunResult, apply_runtime_overrides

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
    device: str | None = None,
    out: Path | None = None,
    tracker: TrackerType | None = None,
    max_frames: int | None = None,
    ground_truth: Path | None = None,
    render_video: bool = False,
) -> RunResult:
    """Shared execution entry point used by both `warehouse-vision run` and `src.cli.run`."""
    parsed = load_config(config)
    effective = apply_runtime_overrides(
        parsed,
        source_uri=source,
        device=device,
        output_dir=out,
        tracker_type=tracker,
        max_frames=max_frames,
        render_video=True if render_video else None,
    )
    runner = PipelineRunner(effective, ground_truth_path=ground_truth)
    return runner.run()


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
    ground_truth: Path | None = typer.Option(  # noqa: B008
        None,
        "--ground-truth",
        help="Optional ground-truth annotation path recorded for downstream MOT evaluation.",
    ),
    render_video: bool = typer.Option(
        False,
        "--render-video",
        "--save-video",
        help="Enable annotated video output when supported.",
    ),
) -> None:
    """Run the video analytics pipeline from a YAML configuration."""
    try:
        result = execute_run(
            config=config,
            source=source,
            device=device,
            out=out,
            tracker=tracker,
            max_frames=max_frames,
            ground_truth=ground_truth,
            render_video=render_video,
        )
    except (ConfigError, FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        typer.secho(f"Run failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    summary = result.summary
    typer.secho(
        f"Completed camera='{summary['camera_id']}' | "
        f"frames={summary['frames_processed']} | "
        f"events={summary['total_events']} | "
        f"avg_fps={summary['avg_fps']} | "
        f"out={result.output_dir}",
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
