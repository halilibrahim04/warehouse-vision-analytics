"""Lazy-imported Ultralytics YOLO 3-class fine-tuning runner with auto-VRAM batching and resume."""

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

DIAGNOSTIC_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".svg")
DIAGNOSTIC_EXACT_NAMES: tuple[str, ...] = ("results.csv", "args.yaml")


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


def collect_diagnostic_artifacts(run_dir: str | Path) -> list[Path]:
    """Collect `results.csv`, `args.yaml`, and all `.png`/`.jpg`/`.jpeg`/`.svg` plots in a run."""
    run_path = Path(run_dir)
    if not run_path.is_dir():
        return []
    artifacts: list[Path] = []
    for entry in sorted(run_path.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        if entry.name in DIAGNOSTIC_EXACT_NAMES or entry.suffix.lower() in DIAGNOSTIC_EXTENSIONS:
            artifacts.append(entry)
    return artifacts


def sync_final_artifacts(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    extra_names: tuple[str, ...] = (
        "best.pt",
        "last.pt",
        "best.onnx",
        "train_summary.json",
        "train.log",
    ),
) -> list[Path]:
    """Atomically sync final weights, logs, summaries, and all diagnostic plots to `dst_dir`."""
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    dst_path.mkdir(parents=True, exist_ok=True)

    candidates: list[Path] = []
    for name in extra_names:
        candidate = src_path / name
        if candidate.is_file():
            candidates.append(candidate)
    candidates.extend(collect_diagnostic_artifacts(src_path))

    synced: list[Path] = []
    seen: set[str] = set()
    for file_path in candidates:
        if file_path.name in seen:
            continue
        seen.add(file_path.name)
        target = dst_path / file_path.name
        if file_path.resolve() != target.resolve():
            atomic_copy_file(file_path, target)
        synced.append(target)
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

    base_model: str = Field(default="yolo11m.pt", min_length=1)
    dataset_yaml: str = Field(
        default="${DATASET_ROOT:-/content/datasets/warehouse_3class}/dataset.yaml",
        min_length=1,
    )
    output_dir: str = Field(
        default="${OUTPUT_ROOT:-outputs}/training/warehouse_3class", min_length=1
    )
    run_name: str = Field(default="yolo11m_warehouse_3class", min_length=1)
    epochs: int = Field(default=50, ge=1)
    imgsz: int = Field(default=1280, ge=320)
    batch: int | float = Field(default=0.80)
    device: str = Field(default="auto", min_length=1)
    cache: CacheOption = Field(default="disk")
    workers: int = Field(default=4, ge=0)
    amp: bool = True
    patience: int = Field(default=30, ge=0)
    seed: int = 42
    optimizer: str = Field(default="auto", min_length=1)
    lr0: float = Field(default=0.005, gt=0.0)
    lrf: float = Field(default=0.01, gt=0.0)
    warmup_epochs: float = Field(default=3.0, ge=0.0)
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


def _to_mapping(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    result: dict[str, Any] = {}
    for cls in reversed(type(obj).__mro__):
        if cls is object:
            continue
        for key, value in cls.__dict__.items():
            if not key.startswith("_") and not callable(value) and not isinstance(value, property):
                result[key] = value
    if hasattr(obj, "__dict__"):
        for key, value in vars(obj).items():
            if not key.startswith("_") and not callable(value):
                result[key] = value
    return result


def _resolve_run_name(
    config: TrainingConfig,
    *,
    base_model_override: str | None,
    resolved_base_model: str,
    run_name_override: str | None,
) -> str:
    if run_name_override is not None:
        cleaned = run_name_override.strip()
        if not cleaned:
            raise ValueError("run_name must not be blank")
        return cleaned
    if base_model_override is not None:
        orig_stem = Path(config.base_model).stem
        new_stem = Path(resolved_base_model).stem
        if new_stem and new_stem != orig_stem and config.run_name.startswith(f"{orig_stem}_"):
            suffix = config.run_name[len(orig_stem) :]
            suffix_core = suffix.lstrip("_")
            if suffix_core and suffix_core in new_stem:
                return new_stem
            return f"{new_stem}{suffix}"
    return config.run_name


def _extract_model_architecture(model: Any) -> dict[str, Any]:
    trainer = getattr(model, "trainer", None)
    inner_model = getattr(trainer, "model", None) or getattr(model, "model", None)
    yaml_dict = getattr(inner_model, "yaml", None)
    yaml_file = getattr(inner_model, "yaml_file", None)
    scale = None
    if isinstance(yaml_dict, Mapping):
        yaml_file = yaml_file or yaml_dict.get("yaml_file")
        scale = yaml_dict.get("scale")

    parameters: int | None = None
    params_fn = getattr(inner_model, "parameters", None)
    if callable(params_fn):
        try:
            parameters = sum(int(p.numel()) for p in params_fn())
        except Exception:
            parameters = None

    return {
        "yaml_file": str(yaml_file) if yaml_file else None,
        "scale": str(scale) if scale else None,
        "parameters": parameters,
    }


def _extract_resumed_metadata(
    model: Any,
    *,
    save_dir: Path | None,
    base_model_override: str | None,
    fallback_base_model: str,
    fallback_run_name: str,
    defaults: dict[str, Any],
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    trainer = getattr(model, "trainer", None)
    trainer_args = _to_mapping(getattr(trainer, "args", None))
    ckpt = getattr(model, "ckpt", None)
    ckpt_train_args = _to_mapping(ckpt.get("train_args")) if isinstance(ckpt, Mapping) else {}
    arch = _extract_model_architecture(model)

    def _non_last_model(candidate: Any) -> str | None:
        if not candidate:
            return None
        text = str(candidate).strip()
        if not text:
            return None
        if Path(text).name.lower() == "last.pt":
            return None
        return text

    effective_base_model = (
        _non_last_model(ckpt_train_args.get("model"))
        or _non_last_model(trainer_args.get("model"))
        or (base_model_override.strip() if base_model_override else None)
        or (f"{Path(arch['yaml_file']).stem}.pt" if arch.get("yaml_file") else None)
        or fallback_base_model
    )

    raw_name = trainer_args.get("name") or ckpt_train_args.get("name")
    if isinstance(raw_name, str) and raw_name.strip():
        effective_run_name = raw_name.strip()
    elif save_dir is not None and save_dir.name:
        effective_run_name = save_dir.name
    else:
        effective_run_name = fallback_run_name

    merged_params = dict(defaults)
    for key in (
        "epochs",
        "patience",
        "imgsz",
        "batch",
        "cache",
        "workers",
        "amp",
        "optimizer",
        "lr0",
        "lrf",
        "warmup_epochs",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "scale",
        "translate",
        "fliplr",
        "mosaic",
        "mixup",
        "close_mosaic",
    ):
        val = trainer_args.get(key)
        if val is None:
            val = ckpt_train_args.get(key)
        if val is not None:
            merged_params[key] = val

    data_val = trainer_args.get("data") or ckpt_train_args.get("data")
    if data_val:
        merged_params["dataset_yaml"] = str(data_val)

    return effective_base_model, effective_run_name, merged_params, arch


def _validate_unit_interval(name: str, value: float) -> float:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value}")
    return value


def run_finetune(
    config: TrainingConfig,
    *,
    base_model_override: str | None = None,
    run_name_override: str | None = None,
    dataset_yaml_override: Path | None = None,
    output_dir_override: Path | None = None,
    device_override: str | None = None,
    epochs_override: int | None = None,
    patience_override: int | None = None,
    imgsz_override: int | None = None,
    batch_override: int | float | str | None = None,
    cache_override: CacheOption | str | bool | None = None,
    workers_override: int | None = None,
    optimizer_override: str | None = None,
    lr0_override: float | None = None,
    lrf_override: float | None = None,
    warmup_epochs_override: float | None = None,
    hsv_h_override: float | None = None,
    hsv_s_override: float | None = None,
    hsv_v_override: float | None = None,
    scale_override: float | None = None,
    mosaic_override: float | None = None,
    mixup_override: float | None = None,
    close_mosaic_override: int | None = None,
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

    resolved_run_name = _resolve_run_name(
        config,
        base_model_override=base_model_override,
        resolved_base_model=resolved_base_model,
        run_name_override=run_name_override,
    )

    resolved_device = _resolve_device(device_override or config.device)
    epochs = epochs_override if epochs_override is not None else config.epochs
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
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

    optimizer = optimizer_override.strip() if optimizer_override is not None else config.optimizer
    if not optimizer:
        raise ValueError("optimizer must not be blank")
    lr0 = lr0_override if lr0_override is not None else config.lr0
    if lr0 <= 0.0:
        raise ValueError(f"lr0 must be > 0, got {lr0}")
    lrf = lrf_override if lrf_override is not None else config.lrf
    if lrf <= 0.0:
        raise ValueError(f"lrf must be > 0, got {lrf}")
    warmup_epochs = (
        warmup_epochs_override if warmup_epochs_override is not None else config.warmup_epochs
    )
    if warmup_epochs < 0.0:
        raise ValueError(f"warmup_epochs must be >= 0, got {warmup_epochs}")

    hsv_h = _validate_unit_interval(
        "hsv_h", hsv_h_override if hsv_h_override is not None else config.hsv_h
    )
    hsv_s = _validate_unit_interval(
        "hsv_s", hsv_s_override if hsv_s_override is not None else config.hsv_s
    )
    hsv_v = _validate_unit_interval(
        "hsv_v", hsv_v_override if hsv_v_override is not None else config.hsv_v
    )
    scale = _validate_unit_interval(
        "scale", scale_override if scale_override is not None else config.scale
    )
    mosaic = _validate_unit_interval(
        "mosaic", mosaic_override if mosaic_override is not None else config.mosaic
    )
    mixup = _validate_unit_interval(
        "mixup", mixup_override if mixup_override is not None else config.mixup
    )
    close_mosaic = (
        close_mosaic_override if close_mosaic_override is not None else config.close_mosaic
    )
    if close_mosaic < 0:
        raise ValueError(f"close_mosaic must be >= 0, got {close_mosaic}")

    if resume_file is None and lr0_override is not None and optimizer.lower() == "auto":
        logger.warning(
            "lr0=%.6g was specified while optimizer='auto'; Ultralytics may override lr0 "
            "automatically. Pass optimizer='SGD' or 'AdamW' to enforce exact lr0.",
            lr0,
        )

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
            "optimizer": optimizer,
            "lr0": lr0,
            "lrf": lrf,
            "warmup_epochs": warmup_epochs,
            "cos_lr": config.cos_lr,
            "hsv_h": hsv_h,
            "hsv_s": hsv_s,
            "hsv_v": hsv_v,
            "scale": scale,
            "translate": config.translate,
            "fliplr": config.fliplr,
            "mosaic": mosaic,
            "mixup": mixup,
            "close_mosaic": close_mosaic,
            "project": str(out_dir / "ultralytics_runs"),
            "name": resolved_run_name,
            "exist_ok": True,
        }
        if config.freeze is not None:
            train_kwargs["freeze"] = config.freeze
        train_results = model.train(**train_kwargs)

    metrics = _extract_training_metrics(train_results)

    # Locate Ultralytics run directory and copy weights + all diagnostic plots to `<output_dir>`.
    save_dir = getattr(train_results, "save_dir", None)
    if save_dir is None and hasattr(model, "trainer"):
        save_dir = getattr(model.trainer, "save_dir", None)
    if save_dir is None and resume_file is not None and resume_file.parent.name == "weights":
        save_dir = resume_file.parent.parent
    run_save_path = Path(save_dir) if save_dir is not None else None

    param_defaults: dict[str, Any] = {
        "dataset_yaml": str(dataset_yaml),
        "epochs": epochs,
        "patience": patience,
        "imgsz": imgsz,
        "batch": batch,
        "cache": cache,
        "workers": workers,
        "amp": config.amp,
        "optimizer": optimizer,
        "lr0": lr0,
        "lrf": lrf,
        "warmup_epochs": warmup_epochs,
        "hsv_h": hsv_h,
        "hsv_s": hsv_s,
        "hsv_v": hsv_v,
        "scale": scale,
        "translate": config.translate,
        "fliplr": config.fliplr,
        "mosaic": mosaic,
        "mixup": mixup,
        "close_mosaic": close_mosaic,
    }
    if resume_file is not None:
        (
            summary_base_model,
            summary_run_name,
            effective_params,
            model_arch,
        ) = _extract_resumed_metadata(
            model,
            save_dir=run_save_path,
            base_model_override=base_model_override,
            fallback_base_model=resolved_base_model,
            fallback_run_name=resolved_run_name,
            defaults=param_defaults,
        )
    else:
        summary_base_model = resolved_base_model
        summary_run_name = resolved_run_name
        effective_params = param_defaults
        model_arch = _extract_model_architecture(model)

    best_dst: Path | None = None
    last_dst: Path | None = None
    copied_reports: list[str] = []

    if run_save_path is not None:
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

        for report_src in collect_diagnostic_artifacts(run_save_path):
            report_dst = out_dir / report_src.name
            if report_src.resolve() != report_dst.resolve():
                atomic_copy_file(report_src, report_dst)
            copied_reports.append(report_src.name)
            if sync_dir is not None and sync_dir.resolve() != out_dir.resolve():
                atomic_copy_file(report_src, sync_dir / report_src.name)

        if sync_dir is not None and sync_dir.resolve() != out_dir.resolve():
            sync_epoch_checkpoints(run_save_path, sync_dir)

    onnx_dst: Path | None = None
    if export_onnx:
        export_imgsz = int(effective_params["imgsz"])
        export_model = model_loader(str(best_dst)) if (model_loader and best_dst) else model
        if model_loader is None and best_dst is not None:
            from ultralytics import YOLO

            export_model = YOLO(str(best_dst))
        exported = export_model.export(
            format="onnx",
            imgsz=export_imgsz,
            opset=config.onnx_opset,
            simplify=True,
        )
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
        "base_model": summary_base_model,
        "model_architecture": model_arch,
        "resumed_from": str(resume_file) if resume_file is not None else None,
        "checkpoint_sync_dir": str(sync_dir) if sync_dir is not None else None,
        "dataset_yaml": str(effective_params["dataset_yaml"]),
        "run_name": summary_run_name,
        "device": resolved_device,
        "epochs": effective_params["epochs"],
        "patience": effective_params["patience"],
        "imgsz": effective_params["imgsz"],
        "batch": effective_params["batch"],
        "cache": effective_params["cache"],
        "workers": effective_params["workers"],
        "amp": effective_params["amp"],
        "optimizer": effective_params["optimizer"],
        "lr0": effective_params["lr0"],
        "lrf": effective_params["lrf"],
        "warmup_epochs": effective_params["warmup_epochs"],
        "augmentations": {
            "hsv_h": effective_params["hsv_h"],
            "hsv_s": effective_params["hsv_s"],
            "hsv_v": effective_params["hsv_v"],
            "scale": effective_params["scale"],
            "translate": effective_params["translate"],
            "fliplr": effective_params["fliplr"],
            "mosaic": effective_params["mosaic"],
            "mixup": effective_params["mixup"],
            "close_mosaic": effective_params["close_mosaic"],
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
