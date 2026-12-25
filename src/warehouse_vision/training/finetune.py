"""Lazy-imported Ultralytics YOLO 3-class fine-tuning runner tuned for Tesla T4 VRAM budgets."""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from warehouse_vision.config.loader import ConfigError, expand_env_vars
from warehouse_vision.training.dataset_builder import CLASS_NAMES

logger = logging.getLogger(__name__)

CacheOption = Literal["ram", "disk", False]

EPOCH_SYNC_ARTIFACTS: tuple[tuple[str, str], ...] = (
    ("weights/last.pt", "last.pt"),
    ("weights/best.pt", "best.pt"),
    ("results.csv", "results.csv"),
)

FINAL_REPORT_ARTIFACTS: tuple[str, ...] = (
    "results.csv",
    "results.png",
    "confusion_matrix_normalized.png",
    "PR_curve.png",
)


def atomic_copy_file(src: str | Path, dst: str | Path) -> Path:
    """Safely copy `src` to `dst` via a same-directory temp file and `os.replace`."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.tmp.{os.getpid()}"
    try:
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dst_path


def sync_epoch_checkpoints(run_dir: str | Path, sync_dir: str | Path) -> list[Path]:
    """Atomically sync `weights/last.pt`, `weights/best.pt`, and `results.csv` to `sync_dir`."""
    run_path = Path(run_dir)
    target_dir = Path(sync_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    synced: list[Path] = []
    for rel_src, dst_name in EPOCH_SYNC_ARTIFACTS:
        src_file = run_path / rel_src
        if src_file.is_file():
            dst_file = target_dir / dst_name
            if src_file.resolve() != dst_file.resolve():
                atomic_copy_file(src_file, dst_file)
            synced.append(dst_file)
    return synced


def build_checkpoint_sync_callback(sync_dir: str | Path) -> Callable[[Any], None]:
    """Create an Ultralytics `on_fit_epoch_end` callback syncing checkpoints atomically."""
    target_dir = Path(sync_dir)

    def _on_fit_epoch_end(trainer: Any) -> None:
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir is None:
            return
        try:
            sync_epoch_checkpoints(Path(save_dir), target_dir)
        except OSError as exc:
            logger.warning("Checkpoint sync to '%s' failed on epoch end: %s", target_dir, exc)

    return _on_fit_epoch_end


def parse_batch_value(raw: int | float | str) -> int | float:
    """Parse Ultralytics batch setting: positive int, -1 (auto), float in (0, 1], or 'auto'."""
    if isinstance(raw, bool):
        raise ValueError("batch cannot be a boolean; use an int (>=1 or -1) or float in (0, 1]")
    if isinstance(raw, int):
        if raw == -1 or raw >= 1:
            return raw
        raise ValueError(f"Invalid integer batch={raw}; expected -1 or >= 1")
    if isinstance(raw, float):
        if math.isfinite(raw) and 0.0 < raw <= 1.0:
            return raw
        raise ValueError(f"Invalid float batch={raw}; expected a VRAM fraction in (0.0, 1.0]")
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text == "auto":
            return -1
        if text and "." not in text and "e" not in text:
            try:
                int_val = int(text)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid batch='{raw}'; expected int (>=1 or -1), float in (0, 1], or 'auto'"
                ) from exc
            if int_val == -1 or int_val >= 1:
                return int_val
            raise ValueError(f"Invalid integer batch={int_val}; expected -1 or >= 1")
        try:
            float_val = float(text)
        except ValueError as exc:
            raise ValueError(
                f"Invalid batch='{raw}'; expected int (>=1 or -1), float in (0, 1], or 'auto'"
            ) from exc
        if math.isfinite(float_val) and 0.0 < float_val <= 1.0:
            return float_val
        raise ValueError(f"Invalid float batch={float_val}; expected a VRAM fraction in (0.0, 1.0]")
    raise ValueError(f"Unsupported batch type '{type(raw).__name__}'")


def parse_cache_value(raw: CacheOption | str | bool) -> CacheOption:
    """Parse Ultralytics dataset cache setting: 'ram', 'disk', or False."""
    if raw is False:
        return False
    if raw is True:
        raise ValueError("Invalid cache=True; expected 'ram', 'disk', or False")
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm == "ram":
            return "ram"
        if norm == "disk":
            return "disk"
        if norm == "false":
            return False
    raise ValueError(f"Invalid cache={raw!r}; expected 'ram', 'disk', or False")


class TrainingConfig(BaseModel):
    """Validated Ultralytics YOLO fine-tuning configuration loaded from YAML."""

    model_config = ConfigDict(frozen=True)

    base_model: str = Field(default="yolo11s.pt", min_length=1)
    dataset_yaml: str = Field(
        default="${DATASET_ROOT:-/content/datasets/warehouse_3class}/dataset.yaml",
        min_length=1,
    )
    output_dir: str = Field(
        default="${OUTPUT_ROOT:-outputs}/training/warehouse_3class", min_length=1
    )
    run_name: str = Field(default="yolo11s_warehouse_3class", min_length=1)
    epochs: int = Field(default=50, ge=1)
    imgsz: int = Field(default=1280, ge=320)
    batch: int | float = Field(default=0.80)
    device: str = Field(default="auto", min_length=1)
    cache: CacheOption = Field(default="disk")
    workers: int = Field(default=4, ge=0)
    amp: bool = True
    patience: int = Field(default=30, ge=0)
    seed: int = 42
    lr0: float = Field(default=0.005, gt=0.0)
    cos_lr: bool = True
    freeze: int | None = Field(default=None, ge=0)
    # Strong lighting/color/scale augmentations for Warehouse_021 domain robustness
    hsv_h: float = Field(default=0.10, ge=0.0, le=1.0)
    hsv_s: float = Field(default=0.70, ge=0.0, le=1.0)
    hsv_v: float = Field(default=0.60, ge=0.0, le=1.0)
    scale: float = Field(default=0.60, ge=0.0, le=1.0)
    translate: float = Field(default=0.10, ge=0.0, le=1.0)
    fliplr: float = Field(default=0.50, ge=0.0, le=1.0)
    mosaic: float = Field(default=0.80, ge=0.0, le=1.0)
    mixup: float = Field(default=0.05, ge=0.0, le=1.0)
    close_mosaic: int = Field(default=10, ge=0)
    export_onnx: bool = False
    onnx_opset: int = Field(default=17, ge=11)

    @field_validator("batch", mode="before")
    @classmethod
    def _validate_batch(cls, value: Any) -> int | float:
        return parse_batch_value(value)

    @field_validator("cache", mode="before")
    @classmethod
    def _validate_cache(cls, value: Any) -> CacheOption:
        return parse_cache_value(value)


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts and metrics produced by `run_finetune`."""

    output_dir: Path
    best_weights_path: Path | None
    onnx_path: Path | None
    summary_json_path: Path
    summary: dict[str, Any]


def load_training_config(
    config_path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
) -> TrainingConfig:
    """Load `TrainingConfig` from a YAML file (root mapping or `training:` subsection)."""
    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"Training config file not found: {path}")

    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to read training config '{path}': {exc}") from exc

    if not isinstance(loaded, Mapping):
        raise ConfigError(f"Training config '{path}' must contain a YAML mapping")

    payload = (
        loaded["training"]
        if "training" in loaded and isinstance(loaded["training"], Mapping)
        else loaded
    )
    expanded = expand_env_vars(dict(payload), env=env)
    try:
        return TrainingConfig.model_validate(expanded)
    except ValidationError as exc:
        raise ConfigError(f"Invalid training configuration:\n{exc}") from exc


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _extract_training_metrics(results: Any) -> dict[str, Any]:
    """Defensively extract mAP50, mAP50-95, and per-class P/R from Ultralytics train results."""
    metrics: dict[str, Any] = {
        "mAP50": None,
        "mAP50_95": None,
        "precision": None,
        "recall": None,
        "per_class": {},
    }
    if results is None:
        return metrics

    results_dict = getattr(results, "results_dict", None)
    if isinstance(results_dict, Mapping):
        for key, target in (
            ("metrics/mAP50(B)", "mAP50"),
            ("metrics/mAP50-95(B)", "mAP50_95"),
            ("metrics/precision(B)", "precision"),
            ("metrics/recall(B)", "recall"),
        ):
            val = results_dict.get(key)
            if val is not None:
                metrics[target] = round(float(val), 6)

    box = getattr(results, "box", None)
    if box is not None:
        if metrics["mAP50"] is None and getattr(box, "map50", None) is not None:
            metrics["mAP50"] = round(float(box.map50), 6)
        if metrics["mAP50_95"] is None and getattr(box, "map", None) is not None:
            metrics["mAP50_95"] = round(float(box.map), 6)
        if metrics["precision"] is None and getattr(box, "mp", None) is not None:
            metrics["precision"] = round(float(box.mp), 6)
        if metrics["recall"] is None and getattr(box, "mr", None) is not None:
            metrics["recall"] = round(float(box.mr), 6)

        names = getattr(results, "names", None) or CLASS_NAMES
        p_arr = getattr(box, "p", None)
        r_arr = getattr(box, "r", None)
        ap50_arr = getattr(box, "ap50", None)
        ap_arr = getattr(box, "ap", None)
        if p_arr is not None and r_arr is not None:
            per_class: dict[str, dict[str, float | None]] = {}
            for idx in range(min(len(p_arr), len(r_arr))):
                cls_name = (
                    str(names[idx])
                    if isinstance(names, Mapping) and idx in names
                    else CLASS_NAMES.get(idx, f"class_{idx}")
                )
                per_class[cls_name] = {
                    "precision": round(float(p_arr[idx]), 6),
                    "recall": round(float(r_arr[idx]), 6),
                    "ap50": round(float(ap50_arr[idx]), 6)
                    if ap50_arr is not None and idx < len(ap50_arr)
                    else None,
                    "ap50_95": round(float(ap_arr[idx]), 6)
                    if ap_arr is not None and idx < len(ap_arr)
                    else None,
                }
            metrics["per_class"] = per_class

    return metrics


def run_finetune(
    config: TrainingConfig,
    *,
    base_model_override: str | None = None,
    dataset_yaml_override: Path | None = None,
    output_dir_override: Path | None = None,
    device_override: str | None = None,
    epochs_override: int | None = None,
    patience_override: int | None = None,
    imgsz_override: int | None = None,
    batch_override: int | float | str | None = None,
    cache_override: CacheOption | str | bool | None = None,
    workers_override: int | None = None,
    export_onnx_override: bool | None = None,
    checkpoint_sync_dir: Path | None = None,
    resume_path: Path | None = None,
    model_loader: Callable[[str], Any] | None = None,
) -> TrainingResult:
    """Run reproducible Ultralytics YOLO 3-class fine-tuning with resume and epoch sync."""
    resume_file: Path | None = None
    if resume_path is not None:
        resume_file = Path(resume_path)
        if not resume_file.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_file}")

    dataset_yaml = Path(dataset_yaml_override or config.dataset_yaml)
    if (resume_file is None or dataset_yaml_override is not None) and not dataset_yaml.is_file():
        raise FileNotFoundError(f"YOLO dataset.yaml not found: {dataset_yaml}")

    out_dir = Path(output_dir_override or config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sync_dir: Path | None = None
    if checkpoint_sync_dir is not None:
        sync_dir = Path(checkpoint_sync_dir)
        sync_dir.mkdir(parents=True, exist_ok=True)

    resolved_base_model = (
        base_model_override.strip() if base_model_override is not None else config.base_model
    )
    if not resolved_base_model:
        raise ValueError("base_model must not be blank")

    resolved_device = _resolve_device(device_override or config.device)
    epochs = epochs_override if epochs_override is not None else config.epochs
    patience = patience_override if patience_override is not None else config.patience
    if patience < 0:
        raise ValueError(f"patience must be >= 0, got {patience}")
    imgsz = imgsz_override if imgsz_override is not None else config.imgsz
    batch: int | float = (
        parse_batch_value(batch_override) if batch_override is not None else config.batch
    )
    cache: CacheOption = (
        parse_cache_value(cache_override) if cache_override is not None else config.cache
    )
    workers = workers_override if workers_override is not None else config.workers
    if workers < 0:
        raise ValueError(f"workers must be >= 0, got {workers}")
    export_onnx = export_onnx_override if export_onnx_override is not None else config.export_onnx

    model_source = str(resume_file) if resume_file is not None else resolved_base_model
    if model_loader is not None:
        model = model_loader(model_source)
    else:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Fine-tuning requires optional [vision] dependencies (`ultralytics`). "
                'Install them in your GPU environment via `pip install -e ".[vision]"`.'
            ) from exc
        model = YOLO(model_source)

    if sync_dir is not None:
        add_cb = getattr(model, "add_callback", None)
        if callable(add_cb):
            add_cb("on_fit_epoch_end", build_checkpoint_sync_callback(sync_dir))

    if resume_file is not None:
        train_results = model.train(resume=True)
    else:
        train_kwargs: dict[str, Any] = {
            "data": str(dataset_yaml),
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": resolved_device,
            "cache": cache,
            "workers": workers,
            "amp": config.amp,
            "patience": patience,
            "seed": config.seed,
            "lr0": config.lr0,
            "cos_lr": config.cos_lr,
            "hsv_h": config.hsv_h,
            "hsv_s": config.hsv_s,
            "hsv_v": config.hsv_v,
            "scale": config.scale,
            "translate": config.translate,
            "fliplr": config.fliplr,
            "mosaic": config.mosaic,
            "mixup": config.mixup,
            "close_mosaic": config.close_mosaic,
            "project": str(out_dir / "ultralytics_runs"),
            "name": config.run_name,
            "exist_ok": True,
        }
        if config.freeze is not None:
            train_kwargs["freeze"] = config.freeze
        train_results = model.train(**train_kwargs)

    metrics = _extract_training_metrics(train_results)

    # Locate Ultralytics run directory and copy weights + report plots to `<output_dir>`.
    save_dir = getattr(train_results, "save_dir", None)
    if save_dir is None and hasattr(model, "trainer"):
        save_dir = getattr(model.trainer, "save_dir", None)
    if save_dir is None and resume_file is not None and resume_file.parent.name == "weights":
        save_dir = resume_file.parent.parent

    best_dst: Path | None = None
    last_dst: Path | None = None
    copied_reports: list[str] = []

    if save_dir is not None:
        run_save_path = Path(save_dir)
        best_src = run_save_path / "weights" / "best.pt"
        if best_src.is_file():
            best_dst = out_dir / "best.pt"
            if best_src.resolve() != best_dst.resolve():
                atomic_copy_file(best_src, best_dst)

        last_src = run_save_path / "weights" / "last.pt"
        if last_src.is_file():
            last_dst = out_dir / "last.pt"
            if last_src.resolve() != last_dst.resolve():
                atomic_copy_file(last_src, last_dst)

        for report_name in FINAL_REPORT_ARTIFACTS:
            report_src = run_save_path / report_name
            if report_src.is_file():
                report_dst = out_dir / report_name
                if report_src.resolve() != report_dst.resolve():
                    atomic_copy_file(report_src, report_dst)
                copied_reports.append(report_name)
                if sync_dir is not None and sync_dir.resolve() != out_dir.resolve():
                    atomic_copy_file(report_src, sync_dir / report_name)

        if sync_dir is not None and sync_dir.resolve() != out_dir.resolve():
            sync_epoch_checkpoints(run_save_path, sync_dir)

    onnx_dst: Path | None = None
    if export_onnx:
        export_model = model_loader(str(best_dst)) if (model_loader and best_dst) else model
        if model_loader is None and best_dst is not None:
            from ultralytics import YOLO

            export_model = YOLO(str(best_dst))
        exported = export_model.export(format="onnx", imgsz=imgsz, opset=config.onnx_opset)
        if exported is not None:
            exp_path = Path(str(exported))
            if exp_path.is_file():
                onnx_dst = out_dir / "best.onnx"
                if exp_path.resolve() != onnx_dst.resolve():
                    atomic_copy_file(exp_path, onnx_dst)
                if sync_dir is not None and sync_dir.resolve() != out_dir.resolve():
                    atomic_copy_file(onnx_dst, sync_dir / "best.onnx")

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "base_model": resolved_base_model,
        "resumed_from": str(resume_file) if resume_file is not None else None,
        "checkpoint_sync_dir": str(sync_dir) if sync_dir is not None else None,
        "dataset_yaml": str(dataset_yaml),
        "run_name": config.run_name,
        "device": resolved_device,
        "epochs": epochs,
        "patience": patience,
        "imgsz": imgsz,
        "batch": batch,
        "cache": cache,
        "workers": workers,
        "amp": config.amp,
        "augmentations": {
            "hsv_h": config.hsv_h,
            "hsv_s": config.hsv_s,
            "hsv_v": config.hsv_v,
            "scale": config.scale,
            "translate": config.translate,
            "fliplr": config.fliplr,
            "mosaic": config.mosaic,
            "mixup": config.mixup,
            "close_mosaic": config.close_mosaic,
        },
        "metrics": metrics,
        "artifacts": {
            "best_pt": best_dst.name if best_dst is not None else None,
            "last_pt": last_dst.name if last_dst is not None else None,
            "best_onnx": onnx_dst.name if onnx_dst is not None else None,
            "train_summary_json": "train_summary.json",
            "reports": copied_reports,
        },
    }
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if sync_dir is not None and sync_dir.resolve() != out_dir.resolve():
        atomic_copy_file(summary_path, sync_dir / "train_summary.json")

    return TrainingResult(
        output_dir=out_dir,
        best_weights_path=best_dst,
        onnx_path=onnx_dst,
        summary_json_path=summary_path,
        summary=summary,
    )
