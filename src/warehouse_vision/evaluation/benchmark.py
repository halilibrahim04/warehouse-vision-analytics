"""YAML-driven comparative ablation and benchmark runner for MOT & latency sweeps."""

from __future__ import annotations

import csv
import itertools
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from warehouse_vision.config.loader import ConfigError, expand_env_vars, load_config
from warehouse_vision.contracts.models import TrackerType
from warehouse_vision.evaluation.mot_metrics import compute_macro_mot_metrics
from warehouse_vision.pipeline.runner import PipelineRunner, apply_runtime_overrides

_VALID_SORT_KEYS = frozenset(
    {
        "hota",
        "deta",
        "assa",
        "idf1",
        "mota",
        "precision",
        "recall",
        "steady_avg_fps",
    }
)

_BENCHMARK_CSV_FIELDS = [
    "rank",
    "experiment",
    "scene",
    "camera_id",
    "status",
    "model_path",
    "imgsz",
    "conf_threshold",
    "tracker_type",
    "use_reid",
    "track_buffer",
    "track_high_thresh",
    "new_track_thresh",
    "frames_processed",
    "hota",
    "deta",
    "assa",
    "loca",
    "idf1",
    "idp",
    "idr",
    "mota",
    "idsw",
    "precision",
    "recall",
    "avg_fps",
    "mean_frame_latency_ms",
    "steady_avg_fps",
    "steady_mean_frame_latency_ms",
    "steady_p50_ms",
    "steady_p95_ms",
    "total_events",
    "run_dir",
    "error",
]


class BenchmarkSceneSpec(BaseModel):
    """Scene and camera selection spec inside a benchmark sweep YAML."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    base_config: str = Field(min_length=1)
    source: str | None = None
    videos_dir: str | None = None
    cameras: list[str] = Field(default_factory=list)
    camera_id: str | None = None
    ground_truth: str | None = None
    fallback_ground_truth: str | None = None
    max_cameras: int | None = Field(default=None, ge=1)
    enabled: bool = True

    @model_validator(mode="after")
    def validate_source_or_videos(self) -> BenchmarkSceneSpec:
        if self.source is None and self.videos_dir is None:
            raise ValueError(f"Scene '{self.name}' must define either 'source' or 'videos_dir'")
        return self


class BenchmarkExperimentSpec(BaseModel):
    """Single experiment configuration overriding detector and tracker parameters."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    model_path: str | None = None
    imgsz: int | None = Field(default=None, gt=0)
    conf_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    tracker_type: TrackerType | None = None
    use_reid: bool | None = None
    track_buffer: int | None = Field(default=None, ge=1)
    track_high_thresh: float | None = Field(default=None, ge=0.0, le=1.0)
    new_track_thresh: float | None = Field(default=None, ge=0.0, le=1.0)
    match_thresh: float | None = Field(default=None, ge=0.0, le=1.0)


class BenchmarkGridSpec(BaseModel):
    """Optional Cartesian sweep axes expanded into individual experiments."""

    model_config = ConfigDict(frozen=True)

    model_path: list[str | None] = Field(default_factory=lambda: [None])
    imgsz: list[int | None] = Field(default_factory=lambda: [None])
    conf_threshold: list[float | None] = Field(default_factory=lambda: [None])
    tracker_type: list[TrackerType | None] = Field(default_factory=lambda: [None])
    use_reid: list[bool | None] = Field(default_factory=lambda: [None])
    track_buffer: list[int | None] = Field(default_factory=lambda: [None])
    track_high_thresh: list[float | None] = Field(default_factory=lambda: [None])
    new_track_thresh: list[float | None] = Field(default_factory=lambda: [None])
    match_thresh: list[float | None] = Field(default_factory=lambda: [None])


class BenchmarkSweepConfig(BaseModel):
    """Top-level validated YAML configuration for a multi-experiment ablation sweep."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(default="warehouse_benchmark", min_length=1)
    description: str = ""
    headless: bool = True
    warmup_frames: int = Field(default=5, ge=0)
    max_frames: int | None = Field(default=None, gt=0)
    skip_missing_scenes: bool = True
    sort_by: str = "hota"
    output_dir: str = Field(default="${OUTPUT_ROOT:-outputs}/benchmarks", min_length=1)
    scenes: list[BenchmarkSceneSpec] = Field(min_length=1)
    experiments: list[BenchmarkExperimentSpec] = Field(default_factory=list)
    grid: BenchmarkGridSpec | None = None

    @field_validator("sort_by")
    @classmethod
    def check_sort_by(cls, value: str) -> str:
        lowered = value.strip().lower()
        if lowered not in _VALID_SORT_KEYS:
            allowed = ", ".join(sorted(_VALID_SORT_KEYS))
            raise ValueError(f"Unsupported sort_by '{value}'. Choose one of: {allowed}")
        return lowered

    def resolved_experiments(self) -> list[BenchmarkExperimentSpec]:
        """Return explicit experiments combined with any Cartesian `grid` combinations."""
        combined: list[BenchmarkExperimentSpec] = list(self.experiments)
        if self.grid is not None:
            g = self.grid
            combos = itertools.product(
                g.model_path,
                g.imgsz,
                g.conf_threshold,
                g.tracker_type,
                g.use_reid,
                g.track_buffer,
                g.track_high_thresh,
                g.new_track_thresh,
                g.match_thresh,
            )
            for idx, (model_p, imgsz, conf, trk, reid, buf, hi, new_t, match) in enumerate(
                combos, start=1
            ):
                if reid is True and trk is not None and trk != TrackerType.BOTSORT:
                    continue
                parts = [f"grid_{idx:02d}"]
                if model_p:
                    parts.append(Path(model_p).stem)
                if imgsz is not None:
                    parts.append(f"sz{imgsz}")
                if conf is not None:
                    parts.append(f"c{int(round(conf * 100)):02d}")
                if trk is not None:
                    parts.append(trk.value)
                if reid is not None:
                    parts.append("reid" if reid else "noreid")
                if buf is not None:
                    parts.append(f"buf{buf}")
                if hi is not None:
                    parts.append(f"hi{int(round(hi * 100)):02d}")
                if new_t is not None:
                    parts.append(f"new{int(round(new_t * 100)):02d}")
                combined.append(
                    BenchmarkExperimentSpec(
                        name="_".join(parts),
                        model_path=model_p,
                        imgsz=imgsz,
                        conf_threshold=conf,
                        tracker_type=trk,
                        use_reid=reid,
                        track_buffer=buf,
                        track_high_thresh=hi,
                        new_track_thresh=new_t,
                        match_thresh=match,
                    )
                )
        return combined

    @model_validator(mode="after")
    def validate_experiments_non_empty_and_unique(self) -> BenchmarkSweepConfig:
        exps = self.resolved_experiments()
        if not exps:
            raise ValueError("Benchmark sweep must define at least one experiment or grid")
        names = [e.name for e in exps]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate experiment names detected in benchmark sweep")
        return self


@dataclass
class BenchmarkRow:
    """Single row in the comparative benchmark table."""

    experiment: str
    scene: str
    camera_id: str
    status: str
    model_path: str
    imgsz: int
    conf_threshold: float
    tracker_type: str
    use_reid: bool
    track_buffer: int
    track_high_thresh: float | None = None
    new_track_thresh: float | None = None
    frames_processed: int = 0
    hota: float | None = None
    deta: float | None = None
    assa: float | None = None
    loca: float | None = None
    idf1: float | None = None
    idp: float | None = None
    idr: float | None = None
    mota: float | None = None
    idsw: int | None = None
    precision: float | None = None
    recall: float | None = None
    avg_fps: float = 0.0
    mean_frame_latency_ms: float = 0.0
    steady_avg_fps: float = 0.0
    steady_mean_frame_latency_ms: float = 0.0
    steady_p50_ms: float = 0.0
    steady_p95_ms: float = 0.0
    total_events: int = 0
    per_class: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_class_macro: dict[str, Any] = field(default_factory=dict)
    run_dir: str = ""
    error: str | None = None
    rank: int | None = None


@dataclass(frozen=True)
class BenchmarkRunResult:
    """Artifacts and rows generated by `BenchmarkRunner.run()`."""

    sweep_name: str
    output_dir: Path
    json_path: Path
    csv_path: Path
    markdown_path: Path
    rows: list[BenchmarkRow]


def load_sweep_config(
    sweep_path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
) -> BenchmarkSweepConfig:
    """Load and validate a `BenchmarkSweepConfig` YAML file."""
    path = Path(sweep_path)
    if not path.is_file():
        raise ConfigError(f"Benchmark sweep file not found: {path}")

    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to read benchmark sweep '{path}': {exc}") from exc

    if not isinstance(loaded, Mapping):
        raise ConfigError(
            f"Benchmark sweep '{path}' must contain a YAML mapping, got {type(loaded).__name__}"
        )

    expanded = expand_env_vars(dict(loaded), env=env)
    try:
        return BenchmarkSweepConfig.model_validate(expanded)
    except ValidationError as exc:
        raise ConfigError(f"Invalid benchmark sweep configuration:\n{exc}") from exc


def _resolve_existing_path(
    raw_path: str | None,
    *,
    search_roots: list[Path],
) -> Path | None:
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    for root in search_roots:
        resolved = root / candidate
        if resolved.exists():
            return resolved
    return None


def _fmt_float(val: float | None, decimals: int = 4) -> str:
    if val is None:
        return "-"
    return f"{val:.{decimals}f}"


def _opt_float(val: Any) -> float | None:
    return None if val is None else float(val)


def _fmt_int(val: int | None) -> str:
    return "-" if val is None else str(val)


def render_benchmark_markdown(
    sweep: BenchmarkSweepConfig,
    rows: list[BenchmarkRow],
    *,
    device: str,
) -> str:
    """Render a sorted Markdown comparison table and executive summary."""
    ok_rows = [r for r in rows if r.status == "ok"]
    lines: list[str] = [
        f"# Benchmark & Ablation Report: `{sweep.name}`",
        "",
    ]
    if sweep.description:
        lines.extend([sweep.description, ""])

    lines.extend(
        [
            f"- **Device:** `{device}` | **Headless:** `{sweep.headless}` | "
            f"**Warmup Frames:** `{sweep.warmup_frames}` | **Sorted By:** `{sweep.sort_by}`",
            f"- **Total Runs:** `{len(rows)}` | **Succeeded:** `{len(ok_rows)}` | "
            f"**Failed/Skipped:** `{len(rows) - len(ok_rows)}`",
            "",
        ]
    )

    if ok_rows:
        best_hota = max(
            ok_rows,
            key=lambda r: (r.hota if r.hota is not None else -1.0, r.steady_avg_fps),
        )
        best_recall = max(
            ok_rows,
            key=lambda r: (r.recall if r.recall is not None else -1.0, r.steady_avg_fps),
        )
        best_fps = max(ok_rows, key=lambda r: r.steady_avg_fps)
        lines.extend(
            [
                "## Highlights",
                "",
                f"- **Best HOTA:** `{best_hota.experiment}` "
                f"({best_hota.scene}/{best_hota.camera_id}) "
                f"— HOTA `{_fmt_float(best_hota.hota)}`, IDF1 `{_fmt_float(best_hota.idf1)}`, "
                f"Recall `{_fmt_float(best_hota.recall)}`, "
                f"Steady FPS `{best_hota.steady_avg_fps:.2f}`",
                f"- **Highest Recall:** `{best_recall.experiment}` "
                f"({best_recall.scene}/{best_recall.camera_id}) "
                f"— Recall `{_fmt_float(best_recall.recall)}`, "
                f"Precision `{_fmt_float(best_recall.precision)}`",
                f"- **Fastest Steady FPS:** `{best_fps.experiment}` "
                f"({best_fps.scene}/{best_fps.camera_id}) "
                f"— Steady FPS `{best_fps.steady_avg_fps:.2f}` "
                f"(`{best_fps.steady_mean_frame_latency_ms:.2f} ms`)",
                "",
            ]
        )

    header = (
        "| Rank | Experiment | Scene | Camera | Model | ImgSz | Conf | Hi/New | "
        "Tracker | Re-ID | Buf | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | "
        "Precision | Recall | Steady FPS | Steady Mean Latency (ms) |"
    )
    sep = (
        "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | :---: | "
        ":--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: |"
    )
    lines.extend(["## Comparison Table", "", header, sep])

    for row in rows:
        model_label = Path(row.model_path).name if row.model_path else "-"
        reid_label = "on" if row.use_reid else "off"
        exp_label = row.experiment if row.status == "ok" else f"{row.experiment} ({row.status})"
        thresh_label = (
            f"{row.track_high_thresh:.2f}/{row.new_track_thresh:.2f}"
            if row.track_high_thresh is not None and row.new_track_thresh is not None
            else "-"
        )
        lines.append(
            f"| {_fmt_int(row.rank)} | {exp_label} | {row.scene} | {row.camera_id} | "
            f"{model_label} | {row.imgsz} | {row.conf_threshold:.2f} | {thresh_label} | "
            f"{row.tracker_type} | {reid_label} | {row.track_buffer} | {_fmt_float(row.hota)} | "
            f"{_fmt_float(row.deta)} | {_fmt_float(row.assa)} | {_fmt_float(row.idf1)} | "
            f"{_fmt_float(row.mota)} | {_fmt_int(row.idsw)} | {_fmt_float(row.precision)} | "
            f"{_fmt_float(row.recall)} | {row.steady_avg_fps:.2f} | "
            f"{row.steady_mean_frame_latency_ms:.2f} |"
        )

    per_class_rows = [r for r in ok_rows if r.per_class]
    if per_class_rows:
        pc_header = (
            "| Rank | Experiment | Scene | Camera | Class | HOTA | DetA | AssA | "
            "IDF1 | MOTA | IDSW | Precision | Recall | GT | Pred |"
        )
        pc_sep = (
            "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        lines.extend(["", "## Per-Class MOT Breakdown", "", pc_header, pc_sep])
        for row in per_class_rows:
            for cls_name, cls_m in row.per_class.items():
                is_absent = int(cls_m.get("num_gt", 0) or 0) == 0 and (
                    int(cls_m.get("num_pred", 0) or 0) == 0
                )
                lines.append(
                    f"| {_fmt_int(row.rank)} | {row.experiment} | {row.scene} | {row.camera_id} | "
                    f"{cls_name} | "
                    f"{'-' if is_absent else _fmt_float(cls_m.get('hota'))} | "
                    f"{'-' if is_absent else _fmt_float(cls_m.get('deta'))} | "
                    f"{'-' if is_absent else _fmt_float(cls_m.get('assa'))} | "
                    f"{'-' if is_absent else _fmt_float(cls_m.get('idf1'))} | "
                    f"{'-' if is_absent else _fmt_float(cls_m.get('mota'))} | "
                    f"{'-' if is_absent else _fmt_int(cls_m.get('idsw'))} | "
                    f"{'-' if is_absent else _fmt_float(cls_m.get('precision'))} | "
                    f"{'-' if is_absent else _fmt_float(cls_m.get('recall'))} | "
                    f"{_fmt_int(cls_m.get('num_gt'))} | "
                    f"{_fmt_int(cls_m.get('num_pred'))} |"
                )

    failed_rows = [r for r in rows if r.status != "ok"]
    if failed_rows:
        lines.extend(["", "## Failed / Skipped Runs", ""])
        for row in failed_rows:
            lines.append(
                f"- `{row.experiment}` ({row.scene}/{row.camera_id}) [{row.status}]: "
                f"{row.error or 'no details'}"
            )

    lines.append("")
    return "\n".join(lines)


class BenchmarkRunner:
    """Executes YAML ablation sweeps and writes JSON, CSV, and Markdown comparison reports."""

    def __init__(
        self,
        sweep_config: BenchmarkSweepConfig,
        *,
        data_root: Path | None = None,
        repo_root: Path | None = None,
        output_dir: Path | None = None,
        device: str = "auto",
        max_frames_override: int | None = None,
        warmup_frames_override: int | None = None,
        fail_fast: bool = False,
    ) -> None:
        self._sweep = sweep_config
        self._data_root = Path(data_root) if data_root is not None else None
        self._repo_root = Path(repo_root) if repo_root is not None else Path.cwd()
        self._output_dir = (
            Path(output_dir) if output_dir is not None else Path(sweep_config.output_dir)
        )
        self._device = device
        self._max_frames = (
            max_frames_override if max_frames_override is not None else sweep_config.max_frames
        )
        self._warmup_frames = (
            warmup_frames_override
            if warmup_frames_override is not None
            else sweep_config.warmup_frames
        )
        self._fail_fast = fail_fast

    def _data_search_roots(self) -> list[Path]:
        roots: list[Path] = []
        if self._data_root is not None:
            roots.append(self._data_root)
        roots.append(self._repo_root)
        return roots

    def _resolve_scene_targets(
        self,
        scene: BenchmarkSceneSpec,
    ) -> tuple[list[tuple[str, str]], Path | None, str | None]:
        """Return `(list[(source_uri, camera_id)], gt_path_or_none, skip_reason_or_none)`."""
        search_roots = self._data_search_roots()

        gt_path = _resolve_existing_path(scene.ground_truth, search_roots=search_roots)
        if gt_path is None and scene.fallback_ground_truth:
            gt_path = _resolve_existing_path(scene.fallback_ground_truth, search_roots=search_roots)

        if scene.source is not None:
            if scene.source == "warehouse_mixed_demo":
                cam_id = scene.camera_id or scene.name
                return ([(scene.source, cam_id)], gt_path, None)
            resolved_src = _resolve_existing_path(scene.source, search_roots=search_roots)
            if resolved_src is None:
                return ([], gt_path, f"Source not found: {scene.source}")
            cam_id = scene.camera_id or resolved_src.stem
            return ([(str(resolved_src), cam_id)], gt_path, None)

        videos_dir = _resolve_existing_path(scene.videos_dir, search_roots=search_roots)
        if videos_dir is None or not videos_dir.is_dir():
            return ([], gt_path, f"Videos directory not found: {scene.videos_dir}")

        if scene.cameras:
            video_paths = [videos_dir / cam_name for cam_name in scene.cameras]
            missing = [str(p) for p in video_paths if not p.is_file()]
            if missing:
                return ([], gt_path, f"Camera video(s) not found: {', '.join(missing)}")
        else:
            video_paths = sorted(videos_dir.glob("*.mp4"))

        if scene.max_cameras is not None:
            video_paths = video_paths[: scene.max_cameras]

        if not video_paths:
            return ([], gt_path, f"No .mp4 videos found in {videos_dir}")

        targets = [(str(vp), scene.camera_id or vp.stem) for vp in video_paths]
        return (targets, gt_path, None)

    def _sort_and_rank(self, rows: list[BenchmarkRow]) -> list[BenchmarkRow]:
        sort_key = self._sweep.sort_by

        def _row_sort_tuple(row: BenchmarkRow) -> tuple[int, float, float, float]:
            is_ok = 1 if row.status == "ok" else 0
            primary = getattr(row, sort_key, None)
            primary_val = float(primary) if primary is not None else -1.0
            idf1_val = float(row.idf1) if row.idf1 is not None else -1.0
            fps_val = float(row.steady_avg_fps)
            return (is_ok, primary_val, idf1_val, fps_val)

        ordered = sorted(rows, key=_row_sort_tuple, reverse=True)
        rank_counter = 1
        for row in ordered:
            if row.status == "ok":
                row.rank = rank_counter
                rank_counter += 1
            else:
                row.rank = None
        return ordered

    def run(self) -> BenchmarkRunResult:
        """Execute all configured scene x experiment combinations and emit report artifacts."""
        self._output_dir.mkdir(parents=True, exist_ok=True)
        experiments = self._sweep.resolved_experiments()
        rows: list[BenchmarkRow] = []

        for scene in self._sweep.scenes:
            if not scene.enabled:
                continue

            base_cfg_path = _resolve_existing_path(
                scene.base_config, search_roots=[self._repo_root]
            )
            if base_cfg_path is None:
                msg = f"Base config not found: {scene.base_config}"
                if not self._sweep.skip_missing_scenes or self._fail_fast:
                    raise FileNotFoundError(msg)
                rows.append(
                    BenchmarkRow(
                        experiment="-",
                        scene=scene.name,
                        camera_id="-",
                        status="skipped",
                        model_path="-",
                        imgsz=0,
                        conf_threshold=0.0,
                        tracker_type="-",
                        use_reid=False,
                        track_buffer=0,
                        error=msg,
                    )
                )
                continue

            base_config = load_config(base_cfg_path)
            targets, gt_path, skip_reason = self._resolve_scene_targets(scene)
            if skip_reason is not None:
                if not self._sweep.skip_missing_scenes:
                    raise FileNotFoundError(skip_reason)
                rows.append(
                    BenchmarkRow(
                        experiment="-",
                        scene=scene.name,
                        camera_id=scene.camera_id or "-",
                        status="skipped",
                        model_path=base_config.detector.model_path or "-",
                        imgsz=base_config.detector.imgsz,
                        conf_threshold=base_config.detector.confidence_threshold,
                        tracker_type=base_config.tracker.tracker_type.value,
                        use_reid=base_config.tracker.with_reid,
                        track_buffer=base_config.tracker.track_buffer,
                        error=skip_reason,
                    )
                )
                continue

            for source_uri, cam_id in targets:
                for exp in experiments:
                    run_out_dir = self._output_dir / "runs" / scene.name / cam_id / exp.name
                    effective_cfg = apply_runtime_overrides(
                        base_config,
                        camera_id=cam_id,
                        source_uri=source_uri,
                        device=self._device,
                        output_dir=run_out_dir,
                        tracker_type=exp.tracker_type,
                        max_frames=self._max_frames,
                        warmup_frames=self._warmup_frames,
                        render_video=False if self._sweep.headless else None,
                        detector_model_path=exp.model_path,
                        detector_imgsz=exp.imgsz,
                        detector_conf_threshold=exp.conf_threshold,
                        tracker_high_thresh=exp.track_high_thresh,
                        tracker_new_track_thresh=exp.new_track_thresh,
                        tracker_with_reid=exp.use_reid,
                        tracker_buffer=exp.track_buffer,
                        tracker_match_thresh=exp.match_thresh,
                    )
                    row = BenchmarkRow(
                        experiment=exp.name,
                        scene=scene.name,
                        camera_id=cam_id,
                        status="ok",
                        model_path=effective_cfg.detector.model_path
                        or effective_cfg.detector.detector_type.value,
                        imgsz=effective_cfg.detector.imgsz,
                        conf_threshold=effective_cfg.detector.confidence_threshold,
                        tracker_type=effective_cfg.tracker.tracker_type.value,
                        use_reid=effective_cfg.tracker.with_reid,
                        track_buffer=effective_cfg.tracker.track_buffer,
                        track_high_thresh=effective_cfg.tracker.track_high_thresh,
                        new_track_thresh=effective_cfg.tracker.new_track_thresh,
                        run_dir=str(run_out_dir),
                    )
                    try:
                        result = PipelineRunner(
                            effective_cfg,
                            ground_truth_path=gt_path,
                            gt_camera_id=cam_id,
                        ).run()
                        summary = result.summary
                        row.frames_processed = int(summary["frames_processed"])
                        row.total_events = int(summary["total_events"])
                        row.avg_fps = float(summary["avg_fps"])
                        row.mean_frame_latency_ms = float(summary["mean_frame_latency_ms"])
                        row.steady_avg_fps = float(summary["steady_avg_fps"])
                        row.steady_mean_frame_latency_ms = float(
                            summary["steady_mean_frame_latency_ms"]
                        )
                        row.steady_p50_ms = float(summary["steady_p50_ms"])
                        row.steady_p95_ms = float(summary["steady_p95_ms"])

                        if result.metrics is not None:
                            m = result.metrics
                            row.hota = _opt_float(m.get("hota"))
                            row.deta = _opt_float(m.get("deta"))
                            row.assa = _opt_float(m.get("assa"))
                            row.loca = _opt_float(m.get("loca"))
                            row.idf1 = _opt_float(m.get("idf1"))
                            row.idp = _opt_float(m.get("idp"))
                            row.idr = _opt_float(m.get("idr"))
                            row.mota = _opt_float(m.get("mota"))
                            row.idsw = int(m["idsw"]) if m.get("idsw") is not None else None
                            row.precision = _opt_float(m.get("precision"))
                            row.recall = _opt_float(m.get("recall"))
                            raw_pc = m.get("per_class")
                            if isinstance(raw_pc, Mapping):
                                normalized_pc: dict[str, dict[str, Any]] = {}
                                for cls_key, cls_val in raw_pc.items():
                                    cls_dict = dict(cls_val)
                                    if (
                                        int(cls_dict.get("num_gt", 0) or 0) == 0
                                        and int(cls_dict.get("num_pred", 0) or 0) == 0
                                    ):
                                        for metric_key in (
                                            "hota",
                                            "deta",
                                            "assa",
                                            "loca",
                                            "idf1",
                                            "idp",
                                            "idr",
                                            "mota",
                                            "precision",
                                            "recall",
                                        ):
                                            cls_dict[metric_key] = None
                                    normalized_pc[str(cls_key)] = cls_dict
                                row.per_class = normalized_pc
                                row.per_class_macro = compute_macro_mot_metrics(normalized_pc)
                    except Exception as exc:
                        row.status = "failed"
                        row.error = f"{type(exc).__name__}: {exc}"
                        if self._fail_fast:
                            raise
                    rows.append(row)

        ranked_rows = self._sort_and_rank(rows)

        json_path = self._output_dir / "benchmark_results.json"
        csv_path = self._output_dir / "benchmark_results.csv"
        md_path = self._output_dir / "benchmark_report.md"

        payload = {
            "sweep_name": self._sweep.name,
            "description": self._sweep.description,
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "device": self._device,
            "headless": self._sweep.headless,
            "warmup_frames": self._warmup_frames,
            "max_frames": self._max_frames,
            "sort_by": self._sweep.sort_by,
            "total_runs": len(ranked_rows),
            "succeeded_runs": sum(1 for r in ranked_rows if r.status == "ok"),
            "failed_runs": sum(1 for r in ranked_rows if r.status == "failed"),
            "skipped_runs": sum(1 for r in ranked_rows if r.status == "skipped"),
            "results": [asdict(r) for r in ranked_rows],
        }
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_BENCHMARK_CSV_FIELDS)
            writer.writeheader()
            for r in ranked_rows:
                raw_dict = asdict(r)
                writer.writerow({field: raw_dict.get(field) for field in _BENCHMARK_CSV_FIELDS})

        markdown_text = render_benchmark_markdown(self._sweep, ranked_rows, device=self._device)
        md_path.write_text(markdown_text, encoding="utf-8")

        return BenchmarkRunResult(
            sweep_name=self._sweep.name,
            output_dir=self._output_dir,
            json_path=json_path,
            csv_path=csv_path,
            markdown_path=md_path,
            rows=ranked_rows,
        )
