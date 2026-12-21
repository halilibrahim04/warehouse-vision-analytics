"""Compatibility entrypoint (`python -m src.cli.benchmark`) delegating to `warehouse_vision.cli`."""

from __future__ import annotations

from pathlib import Path

import typer

from warehouse_vision.cli import execute_benchmark
from warehouse_vision.config.loader import ConfigError

benchmark_app = typer.Typer(
    name="src.cli.benchmark",
    help="Compatibility benchmark runner mirroring `warehouse-vision benchmark`.",
    add_completion=False,
)


@benchmark_app.command()
def main(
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
    """Execute a YAML ablation sweep and write JSON, CSV, and Markdown comparison reports."""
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


if __name__ == "__main__":
    benchmark_app()
