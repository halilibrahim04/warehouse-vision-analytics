"""Lazy-imported BoxMOT 26.x adapter supporting ByteTrack and BoT-SORT behind `BaseTracker`."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import sys
import typing
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from warehouse_vision.contracts.models import (
    Detection,
    FramePacket,
    Track,
    TrackerConfig,
    TrackerType,
)
from warehouse_vision.trackers.base import BaseTracker


@dataclass
class _TrackMeta:
    age_frames: int = 0
    hits: int = 0
    last_center: tuple[float, float] | None = None


@dataclass(frozen=True)
class _BoxMOTSymbols:
    byte_track_cls: type[Any]
    byte_track_config_cls: type[Any]
    bot_sort_cls: type[Any]
    bot_sort_config_cls: type[Any]
    reid_config_cls: type[Any]


def _find_class_in_type_hints(target_cls: type[Any], class_name: str) -> type[Any] | None:
    try:
        hints = typing.get_type_hints(target_cls.__init__)
    except Exception:
        return None

    for hint in hints.values():
        if isinstance(hint, type) and hint.__name__ == class_name:
            return hint
        for arg in typing.get_args(hint):
            if isinstance(arg, type) and arg.__name__ == class_name:
                return arg
    return None


def _resolve_boxmot_class(
    boxmot_mod: Any,
    class_name: str,
    *,
    owner_cls: type[Any] | None = None,
    candidate_modules: tuple[str, ...] = (),
) -> type[Any]:
    direct = getattr(boxmot_mod, class_name, None)
    if isinstance(direct, type):
        return direct

    if owner_cls is not None:
        owner_mod = sys.modules.get(owner_cls.__module__)
        if owner_mod is not None:
            found = getattr(owner_mod, class_name, None)
            if isinstance(found, type):
                return found
        hinted = _find_class_in_type_hints(owner_cls, class_name)
        if hinted is not None:
            return hinted

    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        found = getattr(mod, class_name, None)
        if isinstance(found, type):
            return found

    raise ImportError(
        f"Could not locate '{class_name}' in installed `boxmot` package. "
        'Ensure BoxMOT 26.x is installed via `pip install -e ".[vision]"`.'
    )


def _import_boxmot_symbols() -> _BoxMOTSymbols:
    try:
        import boxmot
    except ImportError as exc:
        raise ImportError(
            "BoxMOT trackers require optional [vision] dependencies (`boxmot>=26.0,<27.0`). "
            'Install them in your GPU environment via `pip install -e ".[vision]"` '
            "or switch `tracker.tracker_type` to `iou` / `mock` for local CPU execution."
        ) from exc

    byte_track_cls = _resolve_boxmot_class(
        boxmot,
        "ByteTrack",
        candidate_modules=("boxmot.trackers.bytetrack.bytetrack", "boxmot.trackers.bytetrack"),
    )
    bot_sort_cls = _resolve_boxmot_class(
        boxmot,
        "BotSort",
        candidate_modules=("boxmot.trackers.botsort.botsort", "boxmot.trackers.botsort"),
    )
    byte_track_config_cls = _resolve_boxmot_class(
        boxmot,
        "ByteTrackConfig",
        owner_cls=byte_track_cls,
        candidate_modules=(
            "boxmot.trackers.bytetrack.bytetrack",
            "boxmot.trackers.bytetrack",
            "boxmot.configs",
            "boxmot.trackers.configs",
        ),
    )
    bot_sort_config_cls = _resolve_boxmot_class(
        boxmot,
        "BotSortConfig",
        owner_cls=bot_sort_cls,
        candidate_modules=(
            "boxmot.trackers.botsort.botsort",
            "boxmot.trackers.botsort",
            "boxmot.configs",
            "boxmot.trackers.configs",
        ),
    )
    reid_config_cls = _resolve_boxmot_class(
        boxmot,
        "ReIDConfig",
        owner_cls=bot_sort_cls,
        candidate_modules=(
            "boxmot.appearance",
            "boxmot.appearance.reid",
            "boxmot.appearance.config",
            "boxmot.reid",
            "boxmot.configs",
        ),
    )
    return _BoxMOTSymbols(
        byte_track_cls=byte_track_cls,
        byte_track_config_cls=byte_track_config_cls,
        bot_sort_cls=bot_sort_cls,
        bot_sort_config_cls=bot_sort_config_cls,
        reid_config_cls=reid_config_cls,
    )


def _valid_dataclass_fields(config_cls: type[Any]) -> set[str]:
    if dataclasses.is_dataclass(config_cls):
        return {f.name for f in dataclasses.fields(config_cls)}
    annotations = getattr(config_cls, "__annotations__", None)
    if isinstance(annotations, Mapping):
        return set(annotations.keys())
    return set()


def _filter_kwargs_for_config(
    config_cls: type[Any],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    valid_fields = _valid_dataclass_fields(config_cls)
    if not valid_fields:
        return dict(params)
    return {key: val for key, val in params.items() if key in valid_fields}


def _accepted_tracker_option_keys(tracker_cls: type[Any]) -> set[str]:
    """Inspect BoxTrackerOptions / explicit constructor kwargs accepted by a BoxMOT 26 tracker."""
    accepted: set[str] = set()
    try:
        sig = inspect.signature(tracker_cls.__init__)
    except (TypeError, ValueError):
        return {"per_class"}

    has_var_kw = False
    for name, param in sig.parameters.items():
        if name in ("self", "config", "kalman", "reid"):
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        else:
            accepted.add(name)

    if has_var_kw:
        try:
            hints = typing.get_type_hints(tracker_cls.__init__, include_extras=True)
        except Exception:
            hints = {}
        for hint in hints.values():
            origin = typing.get_origin(hint)
            if origin is getattr(typing, "Unpack", None):
                for arg in typing.get_args(hint):
                    typed_keys = getattr(arg, "__annotations__", None)
                    if isinstance(typed_keys, Mapping):
                        accepted.update(typed_keys.keys())
        # BoxMOT 26 BoxTrackerOptions always supports `per_class`; keep safe fallback if unannotated
        if not accepted:
            accepted.add("per_class")

    return accepted


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)


def _extract_track_rows(
    raw_tracks: Any,
) -> list[tuple[float, float, float, float, int, float, int]]:
    """Normalize BoxMOT classic ndarray `(N, 7/8)` or v26 TrackResults objects into flat rows."""
    if raw_tracks is None:
        return []

    # 1. BoxMOT v26 TrackResults container exposing vectorized attributes (xyxy, id, conf, cls)
    if hasattr(raw_tracks, "xyxy"):
        xyxy = _to_numpy(raw_tracks.xyxy)
        if xyxy.size == 0:
            return []
        if xyxy.ndim == 1:
            xyxy = xyxy.reshape(1, -1)

        count = xyxy.shape[0]
        raw_ids = None
        for attr in ("id", "track_id", "ids", "track_ids"):
            if hasattr(raw_tracks, attr) and getattr(raw_tracks, attr) is not None:
                raw_ids = _to_numpy(getattr(raw_tracks, attr)).reshape(-1)
                break
        if raw_ids is None:
            return []

        raw_confs: np.ndarray | None = None
        for attr in ("conf", "confidence", "confs", "scores", "score"):
            if hasattr(raw_tracks, attr) and getattr(raw_tracks, attr) is not None:
                raw_confs = _to_numpy(getattr(raw_tracks, attr)).reshape(-1)
                break
        if raw_confs is None:
            raw_confs = np.ones(count, dtype=np.float64)

        raw_cls: np.ndarray | None = None
        for attr in ("cls", "class_id", "classes", "class_ids"):
            if hasattr(raw_tracks, attr) and getattr(raw_tracks, attr) is not None:
                raw_cls = _to_numpy(getattr(raw_tracks, attr)).reshape(-1)
                break
        if raw_cls is None:
            raw_cls = np.zeros(count, dtype=np.float64)

        rows: list[tuple[float, float, float, float, int, float, int]] = []
        for idx in range(count):
            if xyxy.shape[1] < 4:
                continue
            rows.append(
                (
                    float(xyxy[idx, 0]),
                    float(xyxy[idx, 1]),
                    float(xyxy[idx, 2]),
                    float(xyxy[idx, 3]),
                    int(raw_ids[idx]),
                    float(raw_confs[idx]),
                    int(raw_cls[idx]),
                )
            )
        return rows

    # 2. Container exposing `.to_numpy()`, `.numpy()`, `.as_array()`, `.boxes`, or `.tracks`
    for method_name in ("to_numpy", "as_array", "numpy"):
        method = getattr(raw_tracks, method_name, None)
        if callable(method) and not isinstance(raw_tracks, np.ndarray):
            return _extract_track_rows(method())

    for attr_name in ("tracks", "boxes", "detections"):
        nested = getattr(raw_tracks, attr_name, None)
        if nested is not None and nested is not raw_tracks:
            return _extract_track_rows(nested)

    # 3. Classic NumPy ndarray `(N, 7/8)` or 1D `(7/8,)`
    if isinstance(raw_tracks, np.ndarray):
        if raw_tracks.size == 0:
            return []
        arr = np.asarray(raw_tracks, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rows = []
        for row in arr:
            if len(row) < 7:
                continue
            rows.append(
                (
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    int(row[4]),
                    float(row[5]),
                    int(row[6]),
                )
            )
        return rows

    # 4. Iterable of per-track objects or numeric rows
    if isinstance(raw_tracks, Iterable):
        items = list(raw_tracks)
        if not items:
            return []
        first = items[0]
        if any(hasattr(first, attr) for attr in ("xyxy", "bbox", "tlbr")):
            rows = []
            for item in items:
                coords_attr = next(
                    (
                        getattr(item, attr)
                        for attr in ("xyxy", "bbox", "tlbr")
                        if getattr(item, attr, None) is not None
                    ),
                    None,
                )
                id_val = next(
                    (
                        getattr(item, attr)
                        for attr in ("track_id", "id")
                        if getattr(item, attr, None) is not None
                    ),
                    None,
                )
                if coords_attr is None or id_val is None:
                    continue
                coords = _to_numpy(coords_attr).reshape(-1)
                if len(coords) < 4:
                    continue
                conf_val = next(
                    (
                        getattr(item, attr)
                        for attr in ("conf", "confidence", "score")
                        if getattr(item, attr, None) is not None
                    ),
                    1.0,
                )
                cls_val = next(
                    (
                        getattr(item, attr)
                        for attr in ("cls", "class_id", "label")
                        if getattr(item, attr, None) is not None
                    ),
                    0,
                )
                rows.append(
                    (
                        float(coords[0]),
                        float(coords[1]),
                        float(coords[2]),
                        float(coords[3]),
                        int(id_val),
                        float(conf_val),
                        int(cls_val),
                    )
                )
            return rows

        return _extract_track_rows(np.asarray(items, dtype=np.float64))

    return []


class BoxMOTTrackerAdapter(BaseTracker):
    """Decoupled adapter around BoxMOT 26.x `ByteTrack` and `BotSort` with lazy imports.

    Heavy `[vision]` dependencies (`boxmot`, `torch`) are only imported when the tracker
    is actually initialized for inference, keeping local CPU `.venv` lightweight.
    """

    def __init__(
        self,
        config: TrackerConfig,
        *,
        class_mapping: dict[int, str],
        device: str = "cpu",
        det_thresh: float | None = None,
        backend_factory: Callable[[TrackerConfig, str], Any] | None = None,
        symbols_loader: Callable[[], _BoxMOTSymbols] | None = None,
    ) -> None:
        if config.tracker_type not in (TrackerType.BYTETRACK, TrackerType.BOTSORT):
            raise ValueError(
                f"BoxMOTTrackerAdapter only supports bytetrack/botsort, got {config.tracker_type}"
            )
        self._config = config
        self._class_mapping = dict(class_mapping)
        self._device = device
        self._det_thresh_override = det_thresh
        self._backend_factory = backend_factory
        self._symbols_loader = symbols_loader
        self._backend: Any | None = None
        self._meta: dict[int, _TrackMeta] = {}

    def _effective_det_thresh(self) -> float:
        if self._config.det_thresh is not None:
            return float(self._config.det_thresh)
        if self._det_thresh_override is not None:
            return float(self._det_thresh_override)
        return float(self._config.track_low_thresh)

    def _resolve_device(self) -> str:
        if self._device != "auto":
            return self._device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _build_tracker_options(
        self,
        tracker_cls: type[Any],
        *,
        det_thresh: float,
    ) -> dict[str, Any]:
        accepted = _accepted_tracker_option_keys(tracker_cls)
        candidate_options: dict[str, Any] = {
            "per_class": bool(self._config.per_class),
            "max_age": int(self._config.track_buffer),
            "max_lost_frames": int(self._config.track_buffer),
            "det_thresh": float(det_thresh),
        }
        return {k: v for k, v in candidate_options.items() if k in accepted}

    def _build_default_backend(self) -> Any:
        symbols = (
            self._symbols_loader() if self._symbols_loader is not None else _import_boxmot_symbols()
        )
        cfg = self._config
        extra = dict(cfg.extra_params)
        eff_det_thresh = self._effective_det_thresh()
        eff_low_thresh = min(cfg.track_low_thresh, eff_det_thresh)

        if cfg.tracker_type == TrackerType.BYTETRACK:
            raw_bt_params: dict[str, Any] = {
                "track_thresh": cfg.track_high_thresh,
                "min_conf": eff_low_thresh,
                "det_thresh": eff_det_thresh,
                "match_thresh": cfg.match_thresh,
                "max_lost_frames": cfg.track_buffer,
                "max_age": cfg.track_buffer,
                **extra,
            }
            bt_kwargs = _filter_kwargs_for_config(symbols.byte_track_config_cls, raw_bt_params)
            bt_config = symbols.byte_track_config_cls(**bt_kwargs)
            tracker_opts = self._build_tracker_options(
                symbols.byte_track_cls,
                det_thresh=eff_det_thresh,
            )
            return symbols.byte_track_cls(config=bt_config, **tracker_opts)

        # BoT-SORT (BoxMOT 26.x)
        reid_overrides = extra.pop("reid", None)
        raw_bs_params: dict[str, Any] = {
            "det_thresh": eff_det_thresh,
            "track_high_thresh": max(cfg.track_high_thresh, eff_det_thresh),
            "track_low_thresh": eff_low_thresh,
            "new_track_thresh": max(cfg.new_track_thresh, cfg.track_high_thresh),
            "match_thresh": cfg.match_thresh,
            "max_lost_frames": cfg.track_buffer,
            "max_age": cfg.track_buffer,
            "use_embeddings": bool(cfg.with_reid),
            **extra,
        }
        bs_kwargs = _filter_kwargs_for_config(symbols.bot_sort_config_cls, raw_bs_params)
        bs_config = symbols.bot_sort_config_cls(**bs_kwargs)

        reid_config: Any | None = None
        if cfg.with_reid:
            resolved_device = self._resolve_device()
            use_half = resolved_device not in ("cpu", "mps")
            raw_reid_params: dict[str, Any] = {
                "device": resolved_device,
                "precision": "fp16" if use_half else "fp32",
                "allow_download": True,
            }
            if cfg.reid_weights:
                raw_reid_params["model"] = str(cfg.reid_weights)
            if isinstance(reid_overrides, Mapping):
                raw_reid_params.update(reid_overrides)

            reid_kwargs = _filter_kwargs_for_config(symbols.reid_config_cls, raw_reid_params)
            reid_config = symbols.reid_config_cls(**reid_kwargs)

        tracker_opts = self._build_tracker_options(
            symbols.bot_sort_cls,
            det_thresh=eff_det_thresh,
        )
        return symbols.bot_sort_cls(config=bs_config, reid=reid_config, **tracker_opts)

    def _ensure_backend(self) -> Any:
        if self._backend is None:
            if self._backend_factory is not None:
                self._backend = self._backend_factory(self._config, self._resolve_device())
            else:
                self._backend = self._build_default_backend()
        return self._backend

    def reset(self) -> None:
        self._meta.clear()
        if self._backend is not None and hasattr(self._backend, "reset"):
            self._backend.reset()
        else:
            self._backend = None

    def update(self, detections: list[Detection], frame: FramePacket) -> list[Track]:
        backend = self._ensure_backend()

        if detections:
            dets_np = np.asarray(
                [
                    [
                        det.bbox_xyxy[0],
                        det.bbox_xyxy[1],
                        det.bbox_xyxy[2],
                        det.bbox_xyxy[3],
                        det.confidence,
                        float(det.class_id),
                    ]
                    for det in detections
                ],
                dtype=np.float32,
            )
        else:
            dets_np = np.empty((0, 6), dtype=np.float32)

        if frame.image is not None:
            frame_img = frame.image
        elif self._config.with_reid:
            raise ValueError("BoT-SORT with `with_reid=True` requires `frame.image` to be set")
        else:
            frame_img = np.zeros((frame.height, frame.width, 3), dtype=np.uint8)

        raw_tracks = backend.update(dets_np, frame_img)
        parsed_rows = _extract_track_rows(raw_tracks)
        if not parsed_rows:
            return []

        tracks: list[Track] = []
        for x1, y1, x2, y2, track_id, raw_conf, cls_id in parsed_rows:
            if x2 <= x1 or y2 <= y1:
                continue
            conf = float(np.clip(raw_conf, 0.0, 1.0))
            class_name = self._class_mapping.get(cls_id, f"class_{cls_id}")

            meta = self._meta.setdefault(track_id, _TrackMeta())
            meta.age_frames += 1
            meta.hits += 1
            curr_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            velocity: tuple[float, float] | None = None
            if meta.last_center is not None:
                velocity = (
                    curr_center[0] - meta.last_center[0],
                    curr_center[1] - meta.last_center[1],
                )
            meta.last_center = curr_center

            tracks.append(
                Track(
                    track_id=track_id,
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=conf,
                    class_id=cls_id,
                    class_name=class_name,
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    age_frames=meta.age_frames,
                    hits=meta.hits,
                    time_since_update=0,
                    velocity_xy=velocity,
                    is_confirmed=True,
                )
            )

        return tracks
