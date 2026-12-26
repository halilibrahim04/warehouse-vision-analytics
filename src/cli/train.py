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


if __name__ == "__main__":
    train_app()
