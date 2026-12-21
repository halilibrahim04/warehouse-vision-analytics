"""Compatibility entrypoint (`python -m src.cli.run`) delegating to `warehouse_vision.cli`."""

from __future__ import annotations

from pathlib import Path

import typer

from warehouse_vision.cli import execute_run
from warehouse_vision.config.loader import ConfigError
from warehouse_vision.contracts.models import TrackerType

run_app = typer.Typer(
    name="src.cli.run",
    help="Compatibility runner mirroring `warehouse-vision run` for Colab and batch scripts.",
    add_completion=False,
)


@run_app.command()
def main(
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
    """Execute the analytics pipeline using the unified CLI contract."""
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


if __name__ == "__main__":
    run_app()
