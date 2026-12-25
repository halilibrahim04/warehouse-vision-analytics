"""Compatibility entrypoint (`python -m src.cli.train`) for 3-class YOLO fine-tuning."""

from __future__ import annotations

from pathlib import Path

import typer

from warehouse_vision.cli import execute_train
from warehouse_vision.config.loader import ConfigError

train_app = typer.Typer(
    name="src.cli.train",
    help="Compatibility fine-tuning runner mirroring `warehouse-vision train`.",
    add_completion=False,
)


@train_app.command()
def main(
    config: Path = typer.Option(  # noqa: B008
        Path("configs/training/warehouse_3class.yaml"),
        "--config",
        "-c",
        help="Path to training YAML configuration.",
    ),
    base_model: str | None = typer.Option(
        None,
        "--base-model",
        help="Optional override for base pretrained YOLO weights (e.g. yolo11s.pt, yolo11m.pt).",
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
    export_onnx: bool = typer.Option(
        False,
        "--export-onnx",
        help="Also export best.onnx alongside best.pt.",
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
            dataset_yaml=dataset_yaml,
            out=out,
            device=device,
            epochs=epochs,
            patience=patience,
            imgsz=imgsz,
            batch=batch,
            cache=cache,
            workers=workers,
            export_onnx=True if export_onnx else None,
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


if __name__ == "__main__":
    train_app()
